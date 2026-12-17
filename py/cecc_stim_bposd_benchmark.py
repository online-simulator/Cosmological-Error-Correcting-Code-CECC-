import argparse
import time
import numpy as np
import stim

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD
from cecc_export_stim import CECCStimExporter

class SingleSectorBPOSD:
    """単一セクター（Z系またはX系）用の超高速・低次元 BP+OSD-0 ソルバー"""

    def __init__(self, n_checks: int, mech_dict: dict[tuple[int, ...], list], bp_max_iter: int = 35, bp_alpha: float = 0.75):
        self.n_checks = n_checks
        self.bp_max_iter = bp_max_iter
        self.bp_alpha = bp_alpha

        items = list(mech_dict.items())
        self.n_vars = len(items)
        self.H = np.zeros((self.n_checks, self.n_vars), dtype=np.uint8)
        probs = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            for d_id in dets:
                self.H[d_id, j] = 1

        self.prior_llr = np.log((1.0 - probs) / probs)
        self.col_masks = [
            sum(1 << int(idx) for idx in np.flatnonzero(col)) for col in self.H.T
        ]

        check_idx, var_idx = np.nonzero(self.H)
        self.n_edges = len(check_idx)
        self.var_idx = var_idx

        ce_list = [np.flatnonzero(check_idx == c) for c in range(self.n_checks)]
        ve_list = [np.flatnonzero(var_idx == v) for v in range(self.n_vars)]

        max_c_deg = max(len(ce) for ce in ce_list)
        self.pad_ce = np.full((self.n_checks, max_c_deg), self.n_edges, dtype=np.int32)
        for i, ce in enumerate(ce_list):
            self.pad_ce[i, : len(ce)] = ce

        max_v_deg = max(len(ve) for ve in ve_list)
        self.pad_ve = np.full((self.n_vars, max_v_deg), self.n_edges, dtype=np.int32)
        for j, ve in enumerate(ve_list):
            self.pad_ve[j, : len(ve)] = ve

    def decode(self, det_vec: np.ndarray) -> tuple[int, str]:
        if not np.any(det_vec):
            return 0, "CLEAN"

        n_checks, n_vars, n_edges = self.n_checks, self.n_vars, self.n_edges
        syn_sign = 1.0 - 2.0 * det_vec.astype(np.float64)

        v2c = np.full(n_edges + 1, 1e9, dtype=np.float64)
        v2c[:n_edges] = self.prior_llr[self.var_idx]
        c2v = np.zeros(n_edges + 1, dtype=np.float64)

        alpha = self.bp_alpha
        post_llr = self.prior_llr.copy()

        for _ in range(self.bp_max_iter):
            v2c_ce = v2c[self.pad_ce]
            signs = np.where(v2c_ce < 0, -1.0, 1.0)
            abs_vals = np.abs(v2c_ce)

            total_sign = np.prod(signs, axis=1, keepdims=True) * syn_sign[:, None]
            excl_sign = total_sign * signs

            part_idx = np.argpartition(abs_vals, 1, axis=1)
            min1_idx = part_idx[:, 0]
            min1_val = abs_vals[np.arange(n_checks), min1_idx]
            min2_val = abs_vals[np.arange(n_checks), part_idx[:, 1]]

            excl_min = np.broadcast_to(min1_val[:, None], abs_vals.shape).copy()
            excl_min[np.arange(n_checks), min1_idx] = min2_val

            c2v[self.pad_ce] = alpha * excl_sign * excl_min
            c2v[n_edges] = 0.0

            c2v_ve = c2v[self.pad_ve]
            post_llr = self.prior_llr + np.sum(c2v_ve, axis=1)

            hard_est = (post_llr < 0.0).astype(np.uint8)
            if np.array_equal((self.H @ hard_est) % 2, det_vec):
                pred_obs = 0
                for j in np.flatnonzero(hard_est):
                    pred_obs ^= int(self.obs_effects[int(j)])
                return pred_obs, "BP"

            v2c[self.pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9

        # 低次元（約700変数）なので OSD-0 も一瞬で完了
        order = np.argsort(post_llr)
        col_masks = self.col_masks
        rows = [0] * n_checks
        for j in range(n_vars):
            cm = col_masks[int(order[j])]
            bit_j = 1 << j
            while cm:
                lsb = cm & -cm
                rows[lsb.bit_length() - 1] |= bit_j
                cm ^= lsb

        syn_bit = 1 << n_vars
        for i in np.flatnonzero(det_vec):
            rows[int(i)] |= syn_bit

        pivots = []
        r = 0
        for c in range(n_vars):
            if r >= n_checks:
                break
            bit_c = 1 << c
            p = -1
            for i in range(r, n_checks):
                if rows[i] & bit_c:
                    p = i
                    break
            if p == -1:
                continue
            if p != r:
                rows[r], rows[p] = rows[p], rows[r]
            pivots.append(c)
            piv_row = rows[r]
            for i in range(n_checks):
                if i != r and (rows[i] & bit_c):
                    rows[i] ^= piv_row
            r += 1

        pred_obs = 0
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                pred_obs ^= int(self.obs_effects[int(order[pc])])
        return pred_obs, "OSD0"


class FastDecoupledStimDecoder:
    """
    【Z/X セクター自動分離型 Stim DEM デコーダ】
    Stim の検出器座標 (y=0,1 が Z系、y=2,3 が X系) を利用して DEM を2つの独立した
    低次元グラフ（変数数 約11,683 -> 約700）へ自動射影・縮約し、約100倍高速に復号する。
    """

    def __init__(self, dem: stim.DetectorErrorModel, bp_max_iter: int = 35, bp_alpha: float = 0.75):
        coords = dem.get_detector_coordinates()
        self.z_det_ids = sorted([d for d, c in coords.items() if c[1] in (0.0, 1.0)])
        self.x_det_ids = sorted([d for d, c in coords.items() if c[1] in (2.0, 3.0)])

        z_map = {orig_id: new_id for new_id, orig_id in enumerate(self.z_det_ids)}
        x_map = {orig_id: new_id for new_id, orig_id in enumerate(self.x_det_ids)}

        z_mechs: dict[tuple[int, ...], list] = {}
        x_mechs: dict[tuple[int, ...], list] = {}

        def add_mech(target_dict: dict, key: tuple[int, ...], p_val: float, o_mask: int):
            if not key:
                return
            if key not in target_dict:
                target_dict[key] = [p_val, o_mask]
            else:
                p_prev, o_prev = target_dict[key]
                target_dict[key] = [p_prev * (1.0 - p_val) + p_val * (1.0 - p_prev), o_prev]

        for inst in dem.flattened():
            if inst.type != "error":
                continue
            prob = float(inst.args_copy()[0])
            if prob <= 0.0:
                continue

            z_set: set[int] = set()
            x_set: set[int] = set()
            obs_mask = 0

            for target in inst.targets_copy():
                if target.is_relative_detector_id():
                    d_id = target.val
                    if d_id in z_map:
                        nid = z_map[d_id]
                        z_set.symmetric_difference_update((nid,))
                    elif d_id in x_map:
                        nid = x_map[d_id]
                        x_set.symmetric_difference_update((nid,))
                elif target.is_logical_observable_id():
                    obs_mask ^= 1 << target.val

            # Z系とX系それぞれの独立した故障メカニズムとして登録
            add_mech(z_mechs, tuple(sorted(z_set)), prob, obs_mask)
            add_mech(x_mechs, tuple(sorted(x_set)), prob, obs_mask)

        self.z_decoder = SingleSectorBPOSD(len(self.z_det_ids), z_mechs, bp_max_iter, bp_alpha)
        self.x_decoder = SingleSectorBPOSD(len(self.x_det_ids), x_mechs, bp_max_iter, bp_alpha)
        self.total_reduced_vars = self.z_decoder.n_vars + self.x_decoder.n_vars

    def decode_batch(self, dets_batch: np.ndarray) -> tuple[np.ndarray, dict]:
        shots = dets_batch.shape[0]
        pred_obs = np.zeros(shots, dtype=np.int32)
        counts = {"CLEAN": 0, "BP": 0, "OSD0": 0}

        z_dets = dets_batch[:, self.z_det_ids].astype(np.uint8)
        x_dets = dets_batch[:, self.x_det_ids].astype(np.uint8)

        for s in range(shots):
            oz, mz = self.z_decoder.decode(z_dets[s])
            ox, mx = self.x_decoder.decode(x_dets[s])
            # Zメモリ実験では Z系デコーダの論理反転予測が主、Xメモリ実験では X系が主
            pred_obs[s] = oz ^ ox
            if mz == "OSD0" or mx == "OSD0":
                counts["OSD0"] += 1
            elif mz == "BP" or mx == "BP":
                counts["BP"] += 1
            else:
                counts["CLEAN"] += 1

        return pred_obs, counts


def main():
    parser = argparse.ArgumentParser(description="Stim DEM 分離型 BP+OSD 10,000ショット高速ベンチマーク")
    parser.add_argument("--lift", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=10000)
    parser.add_argument("--basis", choices=["Z", "X"], default="Z")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 92)
    print(f"【Stim DEM セクター分離型 BP+OSD ベンチマーク】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] (L={args.lift}, {args.rounds}R, {args.shots:,} shots)")
    print("=" * 92)

    for p_noise in [0.001, 0.002, 0.003]:
        exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=args.basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        t_init = time.perf_counter()
        decoder = FastDecoupledStimDecoder(dem, bp_max_iter=35, bp_alpha=0.75)
        dt_init = time.perf_counter() - t_init

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=args.shots, separate_observables=True)

        actual_obs = np.zeros(args.shots, dtype=np.int32)
        for k in range(dem.num_observables):
            actual_obs |= obs[:, k].astype(np.int32) << k

        t_run = time.perf_counter()
        pred_obs, counts = decoder.decode_batch(dets)
        dt_run = time.perf_counter() - t_run

        logical_errors = int(np.sum(pred_obs != actual_obs))
        retention = (args.shots - logical_errors) / args.shots * 100.0
        ler = logical_errors / args.shots * 100.0

        print(
            f"  -> p={p_noise*100:4.2f}% | 分離DEM変数: {decoder.total_reduced_vars:,} (準備 {dt_init:.2f}s) | "
            f"保持率: {args.shots - logical_errors:,}/{args.shots:,} ({retention:.2f}%) | "
            f"論理エラー率: {ler:.3f}% | 時間: {dt_run:.2f}s "
            f"[CLEAN:{counts['CLEAN']} BP:{counts['BP']} OSD0:{counts['OSD0']}]"
        )


if __name__ == "__main__":
    main()
