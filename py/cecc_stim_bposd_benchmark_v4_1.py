import argparse
import math
import time
import numpy as np
from scipy.special import gamma, zeta
import stim

from cecc_export_stim import CECCStimExporter
from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

# ==============================================================================
# 1. 純粋第一原理定数の厳密定義 (Beal_Pillai.md & Collatz.md 準拠)
# ==============================================================================
PI = math.pi
LN2 = math.log(2.0)
LOG2_E = 1.0 / LN2
EULER_GAMMA = 0.5772156649015329
D_BOSON = 24.0                                      # リーチ格子次元 d_Boson = 24
V_KLEIN = math.log(168.0 + 2.0 * PI)                # ~ 5.16068148

def _xi_adelic(s: float) -> float:
    return (PI ** (-s / 2.0)) * float(gamma(s / 2.0)) * float(zeta(s))

XI_DIGITAL = _xi_adelic(LOG2_E)
XI_ANALOG = _xi_adelic(2.0)

# アデール・ハール測度エントロピー差 dS_0 と零点エネルギー残留ギャップ δ_ZPE
DS0 = math.log2(1.0 + 1.0 / XI_DIGITAL) - math.log2(1.0 + 1.0 / XI_ANALOG)  # ~ -0.83667323
ZPE = -DS0 * LN2                                                            # ~ 0.57993769
DELTA_ZPE = ZPE - EULER_GAMMA                                               # ~ 0.00272203

# 量子並列繰り返し (QPR) もつれ容量天井 capa_0 ~ 5.122695 < ln(168)
CAPA_0_QPR = (-DS0) / (1.0 + DS0)                                           # ~ 5.12269504
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706


class MasterEquationBPOSD_v4:
    """
    【CECC v4.1: マスター方程式適応型 単一セクター BP+OSD-0 デコーダ】
    [変更履歴 v4.0 -> v4.1]
      1. Master Equation M-1 アデール事前 LLR 繰り込みの符号最適化:
         LLR_j^(M1) = ln((1 - p_j)/p_j) - (δ_ZPE / ln 2) * (w_j - 2)
         (高次検出器次数 w_j > 2 の多重フック故障に対する検出感度を向上)
      2. QPR 容量天井 capa_0 に基づく動的打ち切り閾値のリーチ格子次元 (d_Boson = 24) 正規化:
         E_crit = capa_0 * (n_checks / 24.0) * 1.5, early_bp_iter = 8
         (自力収束可能な中ノイズショットは BP に委ね、真のトラッピング領域のみ早期エスカレーション)
      3. アブレーション検証用フラグ (`use_qpr_early_stop`) の追加
    """

    def __init__(
        self,
        n_checks: int,
        mech_dict: dict[tuple[int, ...], list],
        bp_max_iter: int = 35,
        early_bp_iter: int = 8,
        bp_alpha: float = 0.75,
        use_master_eq_opt: bool = True,
        use_qpr_early_stop: bool = True,
    ):
        self.n_checks = n_checks
        self.bp_max_iter = bp_max_iter
        self.early_bp_iter = early_bp_iter
        self.bp_alpha = bp_alpha
        self.use_master_eq_opt = use_master_eq_opt
        self.use_qpr_early_stop = use_qpr_early_stop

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

        # 1. Master Equation M-1 繰り込み事前 LLR (v4.1: 高次フック故障感度最適化)
        base_llr = np.log((1.0 - probs) / probs)
        if self.use_master_eq_opt:
            self.prior_llr = base_llr - ZPE_LLR_SHIFT * (det_weights - 2.0)
        else:
            self.prior_llr = base_llr

        self.mean_prior_llr = float(np.mean(self.prior_llr)) if self.n_vars > 0 else 5.0

        # 2. QPR 容量天井 capa_0 に基づく臨界シンドローム・エントロピー閾値 (v4.1: d_Boson=24 正規化)
        self.qpr_entropy_threshold = CAPA_0_QPR * (float(self.n_checks) / D_BOSON) * 1.5

        # OSD-0 用の列ビットマスク事前構築
        self.col_masks = [
            sum(1 << int(idx) for idx in np.flatnonzero(col)) for col in self.H.T
        ]

        # ベクトル化 Min-Sum BP 用のパディング済みタナーグラフインデックス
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
        syn_weight = int(np.sum(det_vec))
        if syn_weight == 0:
            return 0, "CLEAN"

        # 動的 QPR 打ち切り判定 (v4.1)
        if self.use_master_eq_opt and self.use_qpr_early_stop:
            syn_entropy_load = syn_weight * self.mean_prior_llr
            active_max_iter = (
                self.early_bp_iter
                if syn_entropy_load > self.qpr_entropy_threshold
                else self.bp_max_iter
            )
        else:
            active_max_iter = self.bp_max_iter

        n_checks, n_vars, n_edges = self.n_checks, self.n_vars, self.n_edges
        syn_sign = 1.0 - 2.0 * det_vec.astype(np.float64)

        v2c = np.full(n_edges + 1, 1e9, dtype=np.float64)
        v2c[:n_edges] = self.prior_llr[self.var_idx]
        c2v = np.zeros(n_edges + 1, dtype=np.float64)

        alpha = self.bp_alpha
        post_llr = self.prior_llr.copy()
        c_idx = self._check_arange

        for _ in range(active_max_iter):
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
            if np.array_equal((self.H @ hard_est) % 2, det_vec):
                pred_obs = 0
                for j in np.flatnonzero(hard_est):
                    pred_obs ^= int(self.obs_effects[int(j)])
                return pred_obs, "BP"

            v2c[self.pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9

        # ビット並列 GF(2) OSD-0 フォールバック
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

        tag = "OSD0_QPR" if active_max_iter == self.early_bp_iter else "OSD0"
        return pred_obs, tag


class AdaptiveDecoupledStimDecoder_v4:
    """Stim DetectorErrorModel を対象基底へ分離・縮約する v4.1 適応型デコーダラッパー"""

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        basis: str = "Z",
        bp_max_iter: int = 35,
        early_bp_iter: int = 8,
        bp_alpha: float = 0.75,
        use_master_eq_opt: bool = True,
        use_qpr_early_stop: bool = True,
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
            self.active_decoder = MasterEquationBPOSD_v4(
                len(self.z_det_ids),
                z_mechs,
                bp_max_iter,
                early_bp_iter,
                bp_alpha,
                use_master_eq_opt,
                use_qpr_early_stop,
            )
            self.active_det_ids = self.z_det_ids
        else:
            self.active_decoder = MasterEquationBPOSD_v4(
                len(self.x_det_ids),
                x_mechs,
                bp_max_iter,
                early_bp_iter,
                bp_alpha,
                use_master_eq_opt,
                use_qpr_early_stop,
            )
            self.active_det_ids = self.x_det_ids

        self.total_reduced_vars = self.active_decoder.n_vars

    def decode_batch(self, dets_batch: np.ndarray) -> tuple[np.ndarray, dict]:
        shots = dets_batch.shape[0]
        pred_obs = np.zeros(shots, dtype=np.int32)
        counts = {"CLEAN": 0, "BP": 0, "OSD0": 0, "OSD0_QPR": 0}

        active_dets = dets_batch[:, self.active_det_ids].astype(np.uint8)
        for s in range(shots):
            o_pred, mode = self.active_decoder.decode(active_dets[s])
            pred_obs[s] = o_pred
            counts[mode] += 1

        return pred_obs, counts


def main():
    parser = argparse.ArgumentParser(description="CECC v4.1 マスター方程式適応型 Stim デコーダ検証")
    parser.add_argument("--lift", type=int, default=48, help="クラインリフト周期 L (24, 48, 72, 168)")
    parser.add_argument("--rounds", type=int, default=3, help="シンドローム測定ラウンド数")
    parser.add_argument("--shots", type=int, default=2000, help="テストショット数")
    parser.add_argument("--basis", choices=["Z", "X"], default="Z", help="論理メモリ基底")
    parser.add_argument("--compare-v3", action="store_true", help="従来の標準 BP+OSD (v3) と速度・精度を直接比較")
    parser.add_argument("--no-early-stop", action="store_true", help="QPR早期打ち切りを無効化し、LLR繰り込み単体の精度を検証")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    mode_str = "LLR繰り込み単体 (--no-early-stop)" if args.no_early_stop else "LLR繰り込み + QPR動的打ち切り (v4.1)"
    print("=" * 98)
    print(f"【CECC v4.1 マスター方程式適応型デコーダ検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] (L={args.lift}, {args.rounds}R, Basis {args.basis}, {args.shots:,} shots)")
    print(f"  ・動作モード: {mode_str}")
    print(f"  ・第一原理パラメータ: δ_ZPE = {DELTA_ZPE:.8f} | LLRシフト = -{ZPE_LLR_SHIFT:.6f} | QPR容量天井 capa_0 = {CAPA_0_QPR:.6f}")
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

        # v4.1 (マスター方程式適応型) 実行
        dec_v4 = AdaptiveDecoupledStimDecoder_v4(
            dem,
            basis=args.basis,
            use_master_eq_opt=True,
            use_qpr_early_stop=not args.no_early_stop,
        )
        t0 = time.perf_counter()
        pred_v4, cnt_v4 = dec_v4.decode_batch(dets)
        dt_v4 = time.perf_counter() - t0
        err_v4 = int(np.sum(pred_v4 != actual_obs))
        ler_v4 = err_v4 / args.shots * 100.0

        print(
            f"[v4.1 MasterEq] p={p_noise*100:4.2f}% | 保持: {args.shots - err_v4:,}/{args.shots:,} "
            f"(LER: {ler_v4:5.3f}%) | 時間: {dt_v4:6.2f}s | "
            f"[CLEAN:{cnt_v4['CLEAN']} BP:{cnt_v4['BP']} OSD0:{cnt_v4['OSD0']} QPR早期OSD0:{cnt_v4['OSD0_QPR']}]"
        )

        if args.compare_v3:
            dec_v3 = AdaptiveDecoupledStimDecoder_v4(
                dem, basis=args.basis, use_master_eq_opt=False, use_qpr_early_stop=False
            )
            t1 = time.perf_counter()
            pred_v3, cnt_v3 = dec_v3.decode_batch(dets)
            dt_v3 = time.perf_counter() - t1
            err_v3 = int(np.sum(pred_v3 != actual_obs))
            ler_v3 = err_v3 / args.shots * 100.0
            speedup = dt_v3 / max(dt_v4, 1e-6)
            print(
                f"  └─ [v3 Baseline] LER: {ler_v3:5.3f}% | 時間: {dt_v3:6.2f}s | "
                f"v4高速化倍率: {speedup:4.2f}x [BP:{cnt_v3['BP']} OSD0:{cnt_v3['OSD0']}]"
            )
    print("=" * 98)


if __name__ == "__main__":
    main()
