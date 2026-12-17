import argparse
import time
import numpy as np
import stim

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD
from cecc_export_stim import CECCStimExporter

class StimDEM_BPOSD_Decoder:
    """
    【Google Stim DetectorErrorModel (DEM) 直結 Min-Sum BP + OSD-0 デコーダ】
    - stim.DetectorErrorModel を直接パースし、同一検出器パターンの故障確率を厳密合成して縮約
    - Vectorized Normalized Min-Sum BP (事前LLR重み付き) + LLR順ビット演算 OSD-0 で論理観測量を復元
    """

    def __init__(self, dem: stim.DetectorErrorModel, bp_max_iter: int = 35, bp_alpha: float = 0.75):
        self.bp_max_iter = bp_max_iter
        self.bp_alpha = bp_alpha
        self.num_detectors = dem.num_detectors
        self.num_observables = dem.num_observables

        # 1. DEM 命令のパースと同一検出器パターンの確率縮約
        # key: tuple(sorted_detector_indices), val: [combined_prob, obs_flip_mask]
        merged: dict[tuple[int, ...], list] = {}

        for inst in dem.flattened():
            if inst.type != "error":
                continue
            prob = float(inst.args_copy()[0])
            if prob <= 0.0:
                continue

            det_set: set[int] = set()
            obs_mask = 0
            for target in inst.targets_copy():
                if target.is_relative_detector_id():
                    d_id = target.val
                    if d_id in det_set:
                        det_set.remove(d_id)
                    else:
                        det_set.add(d_id)
                elif target.is_logical_observable_id():
                    obs_mask ^= 1 << target.val

            if not det_set:
                continue

            key = tuple(sorted(det_set))
            if key not in merged:
                merged[key] = [prob, obs_mask]
            else:
                p_prev, o_prev = merged[key]
                # 独立二値事象の排他的発生確率合成: p1(1-p2) + p2(1-p1)
                p_comb = p_prev * (1.0 - prob) + prob * (1.0 - p_prev)
                merged[key] = [p_comb, o_prev]

        items = list(merged.items())
        self.n_vars = len(items)
        self.n_checks = self.num_detectors

        self.H = np.zeros((self.n_checks, self.n_vars), dtype=np.uint8)
        probs = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            for d_id in dets:
                self.H[d_id, j] = 1

        self.prior_llr = np.log((1.0 - probs) / probs)
        self.col_masks = self._cols_to_bitmasks(self.H)

        # 非正則パディング付きタナーグラフインデックスの事前構築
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

    @staticmethod
    def _cols_to_bitmasks(mat: np.ndarray) -> list[int]:
        masks = []
        for col in mat.T:
            m = 0
            for idx in np.flatnonzero(col):
                m |= 1 << int(idx)
            masks.append(m)
        return masks

    def decode_shot(self, det_vec: np.ndarray) -> tuple[int, str]:
        """
        1ショット分の検出器二値ベクトル (shape: (n_checks,)) を復号し、
        (予測論理観測量マスク, 使用モード "CLEAN" / "BP" / "OSD0") を返す。
        """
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

        # OSD-0 フォールバック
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


def main():
    parser = argparse.ArgumentParser(description="Stim DEM × 自作 BP+OSD 10,000ショット高速ベンチマーク")
    parser.add_argument("--lift", type=int, default=48, help="クラインリフト周期 L (デフォルト 48)")
    parser.add_argument("--rounds", type=int, default=3, help="測定ラウンド数 (デフォルト 3)")
    parser.add_argument("--shots", type=int, default=10000, help="テストショット数 (デフォルト 10,000)")
    parser.add_argument("--basis", choices=["Z", "X"], default="Z", help="論理基底 (Z または X)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 90)
    print(f"【Stim DEM 直結 BP+OSD 高速ベンチマーク】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] (L={args.lift}, {args.rounds}R, {args.shots:,} shots)")
    print("=" * 90)

    for p_noise in [0.001, 0.002, 0.003]:
        exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=args.basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        t_dec_init = time.perf_counter()
        decoder = StimDEM_BPOSD_Decoder(dem, bp_max_iter=35, bp_alpha=0.75)
        dt_init = time.perf_counter() - t_dec_init

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=args.shots, separate_observables=True)

        t_run = time.perf_counter()
        logical_errors = 0
        mode_counts = {"CLEAN": 0, "BP": 0, "OSD0": 0}

        for s in range(args.shots):
            det_vec = dets[s].astype(np.uint8)
            actual_obs_mask = 0
            for idx in np.flatnonzero(obs[s]):
                actual_obs_mask |= 1 << int(idx)

            pred_obs_mask, mode = decoder.decode_shot(det_vec)
            mode_counts[mode] += 1
            if pred_obs_mask != actual_obs_mask:
                logical_errors += 1

        dt_run = time.perf_counter() - t_run
        retention = (args.shots - logical_errors) / args.shots * 100.0
        ler = logical_errors / args.shots * 100.0

        print(
            f"  -> p={p_noise*100:4.2f}% | 縮約DEM変数: {decoder.n_vars:,} (準備 {dt_init:.2f}s) | "
            f"保持率: {args.shots - logical_errors:,}/{args.shots:,} ({retention:.2f}%) | "
            f"論理エラー率: {ler:.3f}% | 復号時間: {dt_run:.2f}s "
            f"[CLEAN:{mode_counts['CLEAN']} BP:{mode_counts['BP']} OSD0:{mode_counts['OSD0']}]"
        )


if __name__ == "__main__":
    main()
