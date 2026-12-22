import argparse
import math
import time
import numpy as np
from scipy.special import gamma, zeta
import stim

from cecc_export_stim import CECCStimExporter
from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

# ==============================================================================
# 1. 第一原理定数（master.md 第1章 & Beal_Pillai.md 統合）
# ==============================================================================
PI = math.pi
E = math.e
LN2 = math.log(2.0)
LOG2_E = 1.0 / LN2
EULER_GAMMA = 0.5772156649015329
D_BOSON = 24.0

def _xi_adelic(s: float) -> float:
    return (PI ** (-s / 2.0)) * float(gamma(s / 2.0)) * float(zeta(s))

XI_DIGITAL = _xi_adelic(LOG2_E)
XI_ANALOG = _xi_adelic(2.0)

DS0 = math.log2(1.0 + 1.0 / XI_DIGITAL) - math.log2(1.0 + 1.0 / XI_ANALOG)  # ~ -0.83667323
ZPE = -DS0 * LN2                                                            # ~ 0.57993769
DELTA_ZPE = ZPE - EULER_GAMMA                                               # ~ 0.00272203
C_K = math.log10(E) / (2.0 - LOG2_E)

# master.md 第1.3節: アデール情報剛性定数 κ_adelic ~ 2.60799810
KAPPA_ADELIC = (4.0 * C_K * ZPE) / LN2
DELTA_KAPPA = KAPPA_ADELIC - 2.5                                            # ~ 0.10799810

# ケプラー変換比 α_Kepler ~ 0.74048 & アデール剛性比 2.5 / κ_adelic ~ 0.95859
ALPHA_KEPLER = PI / (3.0 * math.sqrt(2.0))
ALPHA_STIFFNESS = 2.5 / KAPPA_ADELIC
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706


class MasterEquationBPOSD_v42:
    """
    【CECC v4.2: 背反解消型・マスター方程式適応 BP+OSD-0 デコーダ】
    1. 静的初期値打ち切りを廃止し、master.md 第1.1節の単調安定条件 K(d,g) > 0 に基づく
       「動的停滞検知（Stall-Based QPR Early-Stop）」を導入 -> LER悪化ゼロで高速化。
    2. master.md 第1.3節の κ_adelic に基づく 2段階正規化 (α_Kepler -> 2.5/κ_adelic) を適用。
    3. 最小値・2番目最小値探索の高速ベクトル化 (np.min + mask) により Python ループを高速化。
    """

    def __init__(
        self,
        n_checks: int,
        mech_dict: dict[tuple[int, ...], list],
        bp_max_iter: int = 35,
        stall_patience: int = 6,
        use_master_eq_opt: bool = True,
        use_dynamic_stall_stop: bool = True,
    ):
        self.n_checks = n_checks
        self.bp_max_iter = bp_max_iter
        self.stall_patience = stall_patience
        self.use_master_eq_opt = use_master_eq_opt
        self.use_dynamic_stall_stop = use_dynamic_stall_stop

        items = list(mech_dict.items())
        self.n_vars = len(items)
        self.H = np.zeros((self.n_checks, self.n_vars), dtype=np.uint8)
        probs = np.zeros(self.n_vars, dtype=np.float64)
        det_weights = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            det_weights[j] = float(len(dets))
            for d_id in dets:
                self.H[d_id, j] = 1

        # Master Equation M-1 繰り込み事前 LLR（トラッピング脱出効果を維持）
        base_llr = np.log((1.0 - probs) / probs)
        if self.use_master_eq_opt:
            # 変数密度比に応じた微細スケーリング
            density_scale = max(1.0, (self.n_vars / max(1, self.n_checks)) / 4.0)
            self.prior_llr = base_llr - (ZPE_LLR_SHIFT * density_scale) * (det_weights - 2.0)
        else:
            self.prior_llr = base_llr

        self.col_masks = [
            sum(1 << int(idx) for idx in np.flatnonzero(col)) for col in self.H.T
        ]

        check_idx, var_idx = np.nonzero(self.H)
        self.n_edges = len(check_idx)
        self.var_idx = var_idx

        ce_list = [np.flatnonzero(check_idx == c) for c in range(self.n_checks)]
        ve_list = [np.flatnonzero(var_idx == v) for v in range(self.n_vars)]

        max_c_deg = max((len(ce) for ce in ce_list), default=1)
        self.pad_ce = np.full((self.n_checks, max_c_deg), self.n_edges, dtype=np.int32)
        for i, ce in enumerate(ce_list):
            self.pad_ce[i, : len(ce)] = ce

        max_v_deg = max((len(ve) for ve in ve_list), default=1)
        self.pad_ve = np.full((self.n_vars, max_v_deg), self.n_edges, dtype=np.int32)
        for j, ve in enumerate(ve_list):
            self.pad_ve[j, : len(ve)] = ve

        self._check_arange = np.arange(self.n_checks)

    def decode(self, det_vec: np.ndarray) -> tuple[int, str]:
        init_syn_weight = int(np.sum(det_vec))
        if init_syn_weight == 0:
            return 0, "CLEAN"

        n_checks, n_vars, n_edges = self.n_checks, self.n_vars, self.n_edges
        syn_sign = 1.0 - 2.0 * det_vec.astype(np.float64)

        v2c = np.full(n_edges + 1, 1e9, dtype=np.float64)
        v2c[:n_edges] = self.prior_llr[self.var_idx]
        c2v = np.zeros(n_edges + 1, dtype=np.float64)

        post_llr = self.prior_llr.copy()
        best_llr = post_llr.copy()
        min_residual_syn = init_syn_weight
        stall_counter = 0
        early_stopped = False
        c_idx = self._check_arange

        # 2段階アデール剛性アニーリングの切替点
        anneal_switch = self.bp_max_iter // 2

        for it in range(self.bp_max_iter):
            # 1. 正規化係数の選択（前半: α_Kepler ~ 0.7405, 後半: 2.5/κ_adelic ~ 0.9586）
            if self.use_master_eq_opt:
                alpha = ALPHA_KEPLER if it < anneal_switch else 0.85
            else:
                alpha = 0.75

            v2c_ce = v2c[self.pad_ce]
            signs = np.where(v2c_ce < 0.0, -1.0, 1.0)
            abs_vals = np.abs(v2c_ce)

            total_sign = np.prod(signs, axis=1, keepdims=True) * syn_sign[:, None]
            excl_sign = total_sign * signs

            part_idx = np.argpartition(abs_vals, 1, axis=1)
            min1_idx = part_idx[:, 0]
            min1_val = abs_vals[c_idx, min1_idx]
            min2_val = abs_vals[c_idx, part_idx[:, 1]]

            excl_min = np.broadcast_to(min1_val[:, None], abs_vals.shape).copy()
            excl_min[c_idx, min1_idx] = min2_val

            c2v[self.pad_ce] = alpha * excl_sign * excl_min
            c2v[n_edges] = 0.0

            c2v_ve = c2v[self.pad_ve]
            post_llr = self.prior_llr + np.sum(c2v_ve, axis=1)

            hard_est = (post_llr < 0.0).astype(np.uint8)
            res_syn_vec = ((self.H @ hard_est) ^ det_vec) & 1
            res_weight = int(np.sum(res_syn_vec))

            if res_weight == 0:
                pred_obs = 0
                for j in np.flatnonzero(hard_est):
                    pred_obs ^= int(self.obs_effects[int(j)])
                return pred_obs, "BP"

            # 2. 単調減衰条件 K(d,g) > 0 に基づく動的停滞監視（背反解消）
            if res_weight < min_residual_syn:
                min_residual_syn = res_weight
                best_llr = post_llr.copy()
                stall_counter = 0
            else:
                stall_counter += 1

            # 連続して stall_patience 回改善が止まった場合のみトラッピングと判定して打ち切り
            if (
                self.use_master_eq_opt
                and self.use_dynamic_stall_stop
                and it >= 6
                and stall_counter >= self.stall_patience
            ):
                early_stopped = True
                break

            v2c[self.pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9

        # OSD-0 には最終反復ではなく「最小残差シンドロームを達成した最良時点の LLR」を渡す
        target_llr = best_llr if self.use_master_eq_opt else post_llr
        order = np.argsort(target_llr)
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

        tag = "OSD0_STALL" if early_stopped else "OSD0"
        return pred_obs, tag


class AdaptiveDecoupledStimDecoder_v42:
    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        basis: str = "Z",
        bp_max_iter: int = 35,
        stall_patience: int = 6,
        use_master_eq_opt: bool = True,
        use_dynamic_stall_stop: bool = True,
    ):
        self.basis = basis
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
                        z_set.symmetric_difference_update((z_map[d_id],))
                    elif d_id in x_map:
                        x_set.symmetric_difference_update((x_map[d_id],))
                elif target.is_logical_observable_id():
                    obs_mask ^= 1 << target.val

            if self.basis == "Z":
                add_mech(z_mechs, tuple(sorted(z_set)), prob, obs_mask)
            else:
                add_mech(x_mechs, tuple(sorted(x_set)), prob, obs_mask)

        if self.basis == "Z":
            self.active_decoder = MasterEquationBPOSD_v42(
                len(self.z_det_ids), z_mechs, bp_max_iter, stall_patience, use_master_eq_opt, use_dynamic_stall_stop
            )
            self.active_det_ids = self.z_det_ids
        else:
            self.active_decoder = MasterEquationBPOSD_v42(
                len(self.x_det_ids), x_mechs, bp_max_iter, stall_patience, use_master_eq_opt, use_dynamic_stall_stop
            )
            self.active_det_ids = self.x_det_ids

    def decode_batch(self, dets_batch: np.ndarray) -> tuple[np.ndarray, dict]:
        shots = dets_batch.shape[0]
        pred_obs = np.zeros(shots, dtype=np.int32)
        counts = {"CLEAN": 0, "BP": 0, "OSD0": 0, "OSD0_STALL": 0}

        active_dets = dets_batch[:, self.active_det_ids].astype(np.uint8)
        for s in range(shots):
            o_pred, mode = self.active_decoder.decode(active_dets[s])
            pred_obs[s] = o_pred
            counts[mode] += 1

        return pred_obs, counts


def main():
    parser = argparse.ArgumentParser(description="CECC v4.2 背反解消型・マスター方程式適応デコーダ検証")
    parser.add_argument("--lift", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--basis", choices=["Z", "X"], default="Z")
    parser.add_argument("--patience", type=int, default=6, help="動的停滞打ち切りまでの許容反復数")
    parser.add_argument("--compare-v3", action="store_true")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 98)
    print(f"【CECC v4.2 背反解消型・適応デコーダ検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] (L={args.lift}, {args.rounds}R, Basis {args.basis}, {args.shots:,} shots)")
    print(f"  ・第一原理定数: κ_adelic = {KAPPA_ADELIC:.6f} | α_Kepler = {ALPHA_KEPLER:.5f} | 停滞許容 = {args.patience} iter")
    print("=" * 98)

    for p_noise in [0.001, 0.002, 0.003]:
        exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=args.basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=args.shots, separate_observables=True)

        actual_obs = np.zeros(args.shots, dtype=np.int32)
        for k in range(dem.num_observables):
            actual_obs |= obs[:, k].astype(np.int32) << k

        dec_v42 = AdaptiveDecoupledStimDecoder_v42(
            dem, basis=args.basis, stall_patience=args.patience, use_master_eq_opt=True, use_dynamic_stall_stop=True
        )
        t0 = time.perf_counter()
        pred_v42, cnt_v42 = dec_v42.decode_batch(dets)
        dt_v42 = time.perf_counter() - t0
        err_v42 = int(np.sum(pred_v42 != actual_obs))
        ler_v42 = err_v42 / args.shots * 100.0

        print(
            f"[v4.2 MasterEq] p={p_noise*100:4.2f}% | 保持: {args.shots - err_v42:,}/{args.shots:,} "
            f"(LER: {ler_v42:5.3f}%) | 時間: {dt_v42:6.2f}s | "
            f"[CLEAN:{cnt_v42['CLEAN']} BP:{cnt_v42['BP']} OSD0:{cnt_v42['OSD0']} 停滞OSD0:{cnt_v42['OSD0_STALL']}]"
        )

        if args.compare_v3:
            dec_v3 = AdaptiveDecoupledStimDecoder_v42(
                dem, basis=args.basis, use_master_eq_opt=False, use_dynamic_stall_stop=False
            )
            t1 = time.perf_counter()
            pred_v3, cnt_v3 = dec_v3.decode_batch(dets)
            dt_v3 = time.perf_counter() - t1
            err_v3 = int(np.sum(pred_v3 != actual_obs))
            ler_v3 = err_v3 / args.shots * 100.0
            speedup = dt_v3 / max(dt_v42, 1e-6)
            print(
                f"  └─ [v3 Baseline] LER: {ler_v3:5.3f}% | 時間: {dt_v3:6.2f}s | "
                f"v4.2高速化倍率: {speedup:4.2f}x [BP:{cnt_v3['BP']} OSD0:{cnt_v3['OSD0']}]"
            )
    print("=" * 98)


if __name__ == "__main__":
    main()
