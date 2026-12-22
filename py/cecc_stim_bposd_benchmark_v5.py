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

def _xi_adelic(s: float) -> float:
    return (PI ** (-s / 2.0)) * float(gamma(s / 2.0)) * float(zeta(s))

XI_DIGITAL = _xi_adelic(LOG2_E)
XI_ANALOG = _xi_adelic(2.0)

DS0 = math.log2(1.0 + 1.0 / XI_DIGITAL) - math.log2(1.0 + 1.0 / XI_ANALOG)  # ~ -0.83667323
ZPE = -DS0 * LN2                                                            # ~ 0.57993769
DELTA_ZPE = ZPE - EULER_GAMMA                                               # ~ 0.00272203
C_K = math.log10(E) / (2.0 - LOG2_E)

# アデール情報剛性定数 κ_adelic ~ 2.60799810 & ケプラー変換比 α_Kepler ~ 0.74048
KAPPA_ADELIC = (4.0 * C_K * ZPE) / LN2
ALPHA_KEPLER = PI / (3.0 * math.sqrt(2.0))
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706


class TensorBatchMasterEqDecoder_v5:
    """
    【CECC v5.0: テンソル一括バッチ並列・マスター方程式適応 BP+OSD-0 デコーダ】
    1. 非ゼロシンドロームの全ショットを (B, n_checks, deg) テンソルにまとめ、
       NumPy SIMD 演算で一括 BP 復号（収束ショットを反復ごとに動的除外）。
    2. master.md の M-1 LLR 繰り込み・2段階正規化 (α_Kepler -> 0.85)・最良時点 LLR 保存を並列実行。
    3. 未収束トラッピングショットのみを抽出して高速ビット並列 OSD-0 を実行。
    """

    def __init__(
        self,
        n_checks: int,
        mech_dict: dict[tuple[int, ...], list],
        bp_max_iter: int = 35,
        stall_patience: int = 8,
        use_master_eq_opt: bool = True,
    ):
        self.n_checks = n_checks
        self.bp_max_iter = bp_max_iter
        self.stall_patience = stall_patience
        self.use_master_eq_opt = use_master_eq_opt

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

        # Master Equation M-1 繰り込み事前 LLR
        base_llr = np.log((1.0 - probs) / probs)
        if self.use_master_eq_opt:
            density_scale = max(1.0, (self.n_vars / max(1, self.n_checks)) / 4.0)
            self.prior_llr = base_llr - (ZPE_LLR_SHIFT * density_scale) * (det_weights - 2.0)
        else:
            self.prior_llr = base_llr

        # OSD-0 用列ビットマスク事前構築
        self.col_masks = [
            sum(1 << int(idx) for idx in np.flatnonzero(col)) for col in self.H.T
        ]

        # ベクトル化タナーグラフ構築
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

    def _solve_osd0_single(self, det_vec: np.ndarray, target_llr: np.ndarray) -> int:
        """単一トラッピングショットに対する高速ビット並列 GF(2) OSD-0"""
        n_checks, n_vars = self.n_checks, self.n_vars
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
        obs_eff = self.obs_effects
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                pred_obs ^= int(obs_eff[int(order[pc])])
        return pred_obs

    def decode_batch_tensor(self, dets_batch: np.ndarray, chunk_size: int = 512) -> tuple[np.ndarray, dict]:
        """
        全ショットを chunk_size 単位のバッチテンソルで並列復号する。
        (メモリ使用量を抑えつつ CPU キャッシュ効率と SIMD 並列度を最大化)
        """
        total_shots = dets_batch.shape[0]
        pred_obs = np.zeros(total_shots, dtype=np.int32)
        counts = {"CLEAN": 0, "BP": 0, "OSD0": 0, "OSD0_STALL": 0}

        # 1. CLEAN (シンドロームゼロ) ショットを一括分離
        init_weights = np.sum(dets_batch, axis=1)
        clean_mask = init_weights == 0
        counts["CLEAN"] = int(np.sum(clean_mask))

        nonzero_indices = np.flatnonzero(~clean_mask)
        if len(nonzero_indices) == 0:
            return pred_obs, counts

        n_checks, n_vars, n_edges = self.n_checks, self.n_vars, self.n_edges
        anneal_switch = self.bp_max_iter // 2
        c_idx = self._check_arange
        H_T = self.H.T  # (n_vars, n_checks) バッチ行列積用

        # 2. チャンク単位のテンソル並列 BP
        for start in range(0, len(nonzero_indices), chunk_size):
            batch_orig_idx = nonzero_indices[start : start + chunk_size]
            B_init = len(batch_orig_idx)

            active_dets = dets_batch[batch_orig_idx].astype(np.uint8)       # (B, n_checks)
            active_orig = batch_orig_idx.copy()                             # (B,)

            syn_sign = 1.0 - 2.0 * active_dets.astype(np.float64)           # (B, n_checks)
            v2c = np.full((B_init, n_edges + 1), 1e9, dtype=np.float64)
            v2c[:, :n_edges] = self.prior_llr[self.var_idx][None, :]
            c2v = np.zeros((B_init, n_edges + 1), dtype=np.float64)

            best_llr = np.broadcast_to(self.prior_llr, (B_init, n_vars)).copy()
            min_res_w = init_weights[batch_orig_idx].astype(np.int32)
            stall_cnt = np.zeros(B_init, dtype=np.int32)

            # 停滞打ち切りショットを退避するリスト
            osd_queue_dets = []
            osd_queue_llrs = []
            osd_queue_orig = []
            osd_queue_tags = []

            for it in range(self.bp_max_iter):
                B_cur = len(active_orig)
                if B_cur == 0:
                    break

                if self.use_master_eq_opt:
                    alpha = ALPHA_KEPLER if it < anneal_switch else 0.85
                else:
                    alpha = 0.75

                # (B_cur, n_checks, max_c_deg) テンソル一括演算
                v2c_ce = v2c[:, self.pad_ce]
                signs = np.where(v2c_ce < 0.0, -1.0, 1.0)
                abs_vals = np.abs(v2c_ce)

                total_sign = np.prod(signs, axis=2, keepdims=True) * syn_sign[:, :, None]
                excl_sign = total_sign * signs

                part_idx = np.argpartition(abs_vals, 1, axis=2)
                b_idx = np.arange(B_cur)[:, None]
                min1_idx = part_idx[:, :, 0]
                min1_val = abs_vals[b_idx, c_idx[None, :], min1_idx]
                min2_val = abs_vals[b_idx, c_idx[None, :], part_idx[:, :, 1]]

                excl_min = np.broadcast_to(min1_val[:, :, None], abs_vals.shape).copy()
                excl_min[b_idx, c_idx[None, :], min1_idx] = min2_val

                c2v[:, self.pad_ce] = alpha * excl_sign * excl_min
                c2v[:, n_edges] = 0.0

                # Variable-to-Check & 事後 LLR 一括更新
                c2v_ve = c2v[:, self.pad_ve]                                # (B_cur, n_vars, max_v_deg)
                post_llr = self.prior_llr[None, :] + np.sum(c2v_ve, axis=2) # (B_cur, n_vars)

                # バッチ行列積による一括シンドローム判定
                hard_est = (post_llr < 0.0).astype(np.uint8)                # (B_cur, n_vars)
                res_syn = ((hard_est @ H_T) ^ active_dets) & 1              # (B_cur, n_checks)
                res_w = np.sum(res_syn, axis=1)                             # (B_cur,)

                # 1. 収束ショットの確定
                conv_mask = res_w == 0
                if np.any(conv_mask):
                    conv_hard = hard_est[conv_mask]
                    # 観測量フリップを一括 XOR 計算
                    for local_i, g_idx in enumerate(active_orig[conv_mask]):
                        o_pred = 0
                        for j in np.flatnonzero(conv_hard[local_i]):
                            o_pred ^= int(self.obs_effects[int(j)])
                        pred_obs[g_idx] = o_pred
                    counts["BP"] += int(np.sum(conv_mask))

                # 未収束ショットのフィルタリング
                rem_mask = ~conv_mask
                if not np.any(rem_mask):
                    break

                active_dets = active_dets[rem_mask]
                active_orig = active_orig[rem_mask]
                syn_sign = syn_sign[rem_mask]
                v2c = v2c[rem_mask]
                c2v = c2v[rem_mask]
                post_llr = post_llr[rem_mask]
                c2v_ve = c2v_ve[rem_mask]
                best_llr = best_llr[rem_mask]
                min_res_w = min_res_w[rem_mask]
                stall_cnt = stall_cnt[rem_mask]
                res_w = res_w[rem_mask]

                # 2. 単調減衰更新 & 動的停滞検知
                improved = res_w < min_res_w
                if np.any(improved):
                    min_res_w[improved] = res_w[improved]
                    best_llr[improved] = post_llr[improved]
                    stall_cnt[improved] = 0
                stall_cnt[~improved] += 1

                if self.use_master_eq_opt and it >= 6:
                    stall_stop_mask = stall_cnt >= self.stall_patience
                    if np.any(stall_stop_mask):
                        osd_queue_dets.append(active_dets[stall_stop_mask])
                        osd_queue_llrs.append(best_llr[stall_stop_mask])
                        osd_queue_orig.append(active_orig[stall_stop_mask])
                        osd_queue_tags.extend(["OSD0_STALL"] * int(np.sum(stall_stop_mask)))

                    keep_mask = ~stall_stop_mask
                    if not np.any(keep_mask):
                        break
                    active_dets = active_dets[keep_mask]
                    active_orig = active_orig[keep_mask]
                    syn_sign = syn_sign[keep_mask]
                    v2c = v2c[keep_mask]
                    c2v = c2v[keep_mask]
                    post_llr = post_llr[keep_mask]
                    c2v_ve = c2v_ve[keep_mask]
                    best_llr = best_llr[keep_mask]
                    min_res_w = min_res_w[keep_mask]
                    stall_cnt = stall_cnt[keep_mask]

                # 次反復の V2C メッセージ更新
                v2c[:, self.pad_ve] = post_llr[:, :, None] - c2v_ve
                v2c[:, n_edges] = 1e9

            # 最大反復到達後も残った未収束ショットを OSD キューへ追加
            if len(active_orig) > 0:
                osd_queue_dets.append(active_dets)
                osd_queue_llrs.append(best_llr if self.use_master_eq_opt else post_llr)
                osd_queue_orig.append(active_orig)
                osd_queue_tags.extend(["OSD0"] * len(active_orig))

            # 3. 抽出されたトラッピングショットのみ OSD-0 実行
            if osd_queue_orig:
                all_osd_dets = np.vstack(osd_queue_dets)
                all_osd_llrs = np.vstack(osd_queue_llrs)
                all_osd_orig = np.concatenate(osd_queue_orig)
                for idx_q, g_idx in enumerate(all_osd_orig):
                    pred_obs[g_idx] = self._solve_osd0_single(all_osd_dets[idx_q], all_osd_llrs[idx_q])
                    counts[osd_queue_tags[idx_q]] += 1

        return pred_obs, counts


class BatchDecoupledStimDecoder_v5:
    """Stim DetectorErrorModel を対象基底へ分離・縮約する v5.0 テンソル並列デコーダ"""

    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        basis: str = "Z",
        bp_max_iter: int = 35,
        stall_patience: int = 8,
        use_master_eq_opt: bool = True,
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
            self.active_decoder = TensorBatchMasterEqDecoder_v5(
                len(self.z_det_ids), z_mechs, bp_max_iter, stall_patience, use_master_eq_opt
            )
            self.active_det_ids = self.z_det_ids
        else:
            self.active_decoder = TensorBatchMasterEqDecoder_v5(
                len(self.x_det_ids), x_mechs, bp_max_iter, stall_patience, use_master_eq_opt
            )
            self.active_det_ids = self.x_det_ids

    def decode_batch(self, dets_batch: np.ndarray, chunk_size: int = 512) -> tuple[np.ndarray, dict]:
        active_dets = dets_batch[:, self.active_det_ids].astype(np.uint8)
        return self.active_decoder.decode_batch_tensor(active_dets, chunk_size=chunk_size)


def main():
    parser = argparse.ArgumentParser(description="CECC v5.0 テンソル一括バッチ並列デコーダ検証")
    parser.add_argument("--lift", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--basis", choices=["Z", "X"], default="Z")
    parser.add_argument("--patience", type=int, default=8, help="動的停滞打ち切りまでの許容反復数")
    parser.add_argument("--chunk", type=int, default=512, help="バッチテンソルのチャンクサイズ")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 98)
    print(f"【CECC v5.0 テンソル一括バッチ並列検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] (L={args.lift}, {args.rounds}R, Basis {args.basis}, {args.shots:,} shots)")
    print(f"  ・アーキテクチャ: 3Dテンソル並列BP (Chunk={args.chunk}) + 動的バッチ縮小 + ビット並列OSD-0")
    print(f"  ・第一原理定数  : κ_adelic = {KAPPA_ADELIC:.6f} | α_Kepler = {ALPHA_KEPLER:.5f} | 停滞許容 = {args.patience} iter")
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

        dec_v5 = BatchDecoupledStimDecoder_v5(
            dem, basis=args.basis, stall_patience=args.patience, use_master_eq_opt=True
        )
        t0 = time.perf_counter()
        pred_v5, cnt_v5 = dec_v5.decode_batch(dets, chunk_size=args.chunk)
        dt_v5 = time.perf_counter() - t0
        err_v5 = int(np.sum(pred_v5 != actual_obs))
        ler_v5 = err_v5 / args.shots * 100.0

        print(
            f"[v5.0 TensorBatch] p={p_noise*100:4.2f}% | 保持: {args.shots - err_v5:,}/{args.shots:,} "
            f"(LER: {ler_v5:5.3f}%) | 時間: {dt_v5:6.2f}s | "
            f"[CLEAN:{cnt_v5['CLEAN']} BP:{cnt_v5['BP']} OSD0:{cnt_v5['OSD0']} 停滞OSD0:{cnt_v5['OSD0_STALL']}]"
        )
    print("=" * 98)


if __name__ == "__main__":
    main()
