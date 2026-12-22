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

# master.md 第1.3節: アデール情報剛性定数 κ_adelic ~ 2.60799810
KAPPA_ADELIC = (4.0 * C_K * ZPE) / LN2
DELTA_KAPPA = KAPPA_ADELIC - 2.5                                            # ~ 0.10799810

# ケプラー変換比 α_Kepler ~ 0.74048 & 零点エネルギー LLR シフト
ALPHA_KEPLER = PI / (3.0 * math.sqrt(2.0))
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706


class FastBitpackedMasterEqDecoder_v6:
    """
    【CECC v6.0: O(1) DEM辞書 ＋ 高速ベクトル化BP ＋ uint64 SIMD OSD-0 デコーダ】
    1. Layer 1 (CLEAN): シンドロームゼロ即決
    2. Layer 2 (LOOKUP_W12): DEM 単一・二重故障ハッシュ辞書による O(1) 即時復元
    3. Layer 3 (BP): v4.2 の2段階アデール正規化 (α_Kepler -> 0.85) ＋ 動的停滞監視
       （np.argpartition を廃止し、マスク付き 2-pass np.min で高速化）
    4. Layer 4 (OSD0): uint64 64ビットブロックパック SIMD 演算による高速 GF(2) ガウス消去
    """

    def __init__(
        self,
        n_checks: int,
        mech_dict: dict[tuple[int, ...], list],
        bp_max_iter: int = 35,
        stall_patience: int = 6,
        use_master_eq_opt: bool = True,
        use_dynamic_stall_stop: bool = True,
        max_w2_lookup_vars: int = 1200,
    ):
        self.n_checks = n_checks
        self.bp_max_iter = bp_max_iter
        self.stall_patience = stall_patience
        self.use_master_eq_opt = use_master_eq_opt
        self.use_dynamic_stall_stop = use_dynamic_stall_stop

        # 確率降順（事前LLR昇順）にソートして保持（辞書構築と列順序の効率化）
        items = sorted(mech_dict.items(), key=lambda kv: kv[1][0], reverse=True)
        self.n_vars = len(items)
        self.H = np.zeros((self.n_checks, self.n_vars), dtype=np.uint8)
        probs = np.zeros(self.n_vars, dtype=np.float64)
        det_weights = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        col_syns: list[int] = []
        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            det_weights[j] = float(len(dets))
            syn_int = 0
            for d_id in dets:
                self.H[d_id, j] = 1
                syn_int |= 1 << int(d_id)
            col_syns.append(syn_int)

        # Master Equation M-1 繰り込み事前 LLR（v4.2 と完全同一の数理仕様）
        base_llr = np.log((1.0 - probs) / probs)
        if self.use_master_eq_opt:
            density_scale = max(1.0, (self.n_vars / max(1, self.n_checks)) / 4.0)
            self.prior_llr = base_llr - (ZPE_LLR_SHIFT * density_scale) * (det_weights - 2.0)
        else:
            self.prior_llr = base_llr

        # ----------------------------------------------------------------------
        # Layer 2: O(1) DEM シンドロームハッシュ辞書（Weight-1 & 主要 Weight-2）
        # ----------------------------------------------------------------------
        self.syndrome_table: dict[int, int] = {0: 0}
        self._build_dem_lookup_table(col_syns, probs, max_w2_vars=max_w2_lookup_vars)

        # ----------------------------------------------------------------------
        # Layer 3: 高速 Min-Sum BP 用タナーグラフ構造
        # ----------------------------------------------------------------------
        check_idx, var_idx = np.nonzero(self.H)
        self.n_edges = len(check_idx)
        self.var_idx = var_idx

        ce_list = [np.flatnonzero(check_idx == c) for c in range(self.n_checks)]
        ve_list = [np.flatnonzero(var_idx == v) for v in range(self.n_vars)]

        self.max_c_deg = max((len(ce) for ce in ce_list), default=1)
        self.pad_ce = np.full((self.n_checks, self.max_c_deg), self.n_edges, dtype=np.int32)
        for i, ce in enumerate(ce_list):
            self.pad_ce[i, : len(ce)] = ce

        self.max_v_deg = max((len(ve) for ve in ve_list), default=1)
        self.pad_ve = np.full((self.n_vars, self.max_v_deg), self.n_edges, dtype=np.int32)
        for j, ve in enumerate(ve_list):
            self.pad_ve[j, : len(ve)] = ve

        self._check_arange = np.arange(self.n_checks)

        # ----------------------------------------------------------------------
        # Layer 4: OSD-0 用事前計算構造（uint64 ブロックサイズ等）
        # ----------------------------------------------------------------------
        self.n_words = (self.n_vars + 63) // 64
        self._word_indices = np.arange(self.n_vars, dtype=np.int32) // 64
        self._bit_shifts = (np.arange(self.n_vars, dtype=np.uint64) % 64)
        self._bit_masks = np.uint64(1) << self._bit_shifts

    def _build_dem_lookup_table(self, col_syns: list[int], probs: np.ndarray, max_w2_vars: int):
        """
        DEM 故障メカニズムの確率優先 O(1) シンドローム辞書を構築する。
        同一シンドロームに複数パターンが衝突した場合は、結合発生確率が高い方を優先保持する。
        """
        best_prob: dict[int, float] = {0: 1.0}
        table = self.syndrome_table
        obs_eff = self.obs_effects

        # 1. 全 Weight-1 故障を登録
        for j, s1 in enumerate(col_syns):
            p1 = float(probs[j])
            if s1 not in best_prob or p1 > best_prob[s1]:
                best_prob[s1] = p1
                table[s1] = int(obs_eff[j])

        # 2. 確率上位 max_w2_vars 個の故障ペア（Weight-2）を登録
        n_w2 = min(self.n_vars, max_w2_vars)
        for j1 in range(n_w2):
            s1 = col_syns[j1]
            p1 = float(probs[j1])
            o1 = int(obs_eff[j1])
            for j2 in range(j1 + 1, n_w2):
                s12 = s1 ^ col_syns[j2]
                p12 = p1 * float(probs[j2])
                if s12 not in best_prob or p12 > best_prob[s12]:
                    best_prob[s12] = p12
                    table[s12] = o1 ^ int(obs_eff[j2])

    def _solve_osd0_uint64_simd(self, det_vec: np.ndarray, target_llr: np.ndarray) -> int:
        """
        【uint64 64ビットブロックパック SIMD 演算による超高速 GF(2) OSD-0】
        - 行列 H[:, order] を 64ビット幅の uint64 配列 (n_checks, n_words) へ一括パック。
        - ガウス・ジョルダン消去法の行 XOR を 64列同時（SIMD命令）で実行し、
          Python 整数オブジェクトの生成・シフトオーバーヘッドを完全に排除する。
        """
        n_checks, n_vars, n_words = self.n_checks, self.n_vars, self.n_words
        order = np.argsort(target_llr)

        # H[:, order] を (n_checks, n_words) の uint64 ビットパック行列へ高速変換
        H_ord = self.H[:, order]  # (n_checks, n_vars) uint8
        pad_cols = n_words * 64 - n_vars
        if pad_cols > 0:
            H_padded = np.pad(H_ord, ((0, 0), (0, pad_cols)), mode="constant")
        else:
            H_padded = H_ord

        # packbits(..., bitorder='little') -> 連続メモリ化 -> view(uint64)
        packed_bytes = np.ascontiguousarray(np.packbits(H_padded, axis=1, bitorder="little"))
        packed_u64 = packed_bytes.view(np.uint64)
        rhs = det_vec.copy()

        pivots = []
        r = 0
        for c in range(n_vars):
            if r >= n_checks:
                break
            w_idx = c >> 6
            b_mask = np.uint64(1) << np.uint64(c & 63)

            col_words = packed_u64[r:, w_idx]
            nz = np.flatnonzero(col_words & b_mask)
            if len(nz) == 0:
                continue

            p = int(nz[0]) + r
            if p != r:
                packed_u64[[r, p]] = packed_u64[[p, r]]
                rhs[r], rhs[p] = rhs[p], rhs[r]

            pivots.append(c)

            # ピボット行以外の該当行を uint64 ブロック単位で C レベル一括 XOR
            target_mask = (packed_u64[:, w_idx] & b_mask) != 0
            target_mask[r] = False
            if np.any(target_mask):
                packed_u64[target_mask] ^= packed_u64[r]
                if rhs[r]:
                    rhs[target_mask] ^= 1

            r += 1

        pred_obs = 0
        obs_eff = self.obs_effects
        for ri, pc in enumerate(pivots):
            if rhs[ri]:
                pred_obs ^= int(obs_eff[int(order[pc])])
        return pred_obs

    def decode(self, det_vec: np.ndarray, syn_int: int) -> tuple[int, str]:
        # 1. Layer 1 & Layer 2: CLEAN (0) および O(1) DEM シンドローム辞書照合
        if syn_int == 0:
            return 0, "CLEAN"
        hit_obs = self.syndrome_table.get(syn_int)
        if hit_obs is not None:
            return hit_obs, "LOOKUP"

        # 2. Layer 3: v4.2 適応型 Normalized Min-Sum BP（2-pass 高速最小値抽出）
        init_syn_weight = int(np.sum(det_vec))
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
        anneal_switch = self.bp_max_iter // 2

        for it in range(self.bp_max_iter):
            if self.use_master_eq_opt:
                alpha = ALPHA_KEPLER if it < anneal_switch else 0.85
            else:
                alpha = 0.75

            v2c_ce = v2c[self.pad_ce]
            signs = np.where(v2c_ce < 0.0, -1.0, 1.0)
            abs_vals = np.abs(v2c_ce)

            total_sign = np.prod(signs, axis=1, keepdims=True) * syn_sign[:, None]
            excl_sign = total_sign * signs

            # argpartition より高速な 2-pass 最小値抽出
            min1_idx = np.argmin(abs_vals, axis=1)
            min1_val = abs_vals[c_idx, min1_idx]
            abs_vals[c_idx, min1_idx] = 1e9
            min2_val = np.min(abs_vals, axis=1)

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

            # 単調減衰条件 K(d,g) > 0 に基づく動的停滞監視（v4.2 同一）
            if res_weight < min_residual_syn:
                min_residual_syn = res_weight
                best_llr = post_llr.copy()
                stall_counter = 0
            else:
                stall_counter += 1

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

        # 3. Layer 4: uint64 SIMD 高速 OSD-0（最良時点 LLR を使用）
        target_llr = best_llr if self.use_master_eq_opt else post_llr
        pred_obs = self._solve_osd0_uint64_simd(det_vec, target_llr)
        tag = "OSD0_STALL" if early_stopped else "OSD0"
        return pred_obs, tag


class AdaptiveDecoupledStimDecoder_v6:
    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        basis: str = "Z",
        bp_max_iter: int = 35,
        stall_patience: int = 6,
        use_master_eq_opt: bool = True,
        use_dynamic_stall_stop: bool = True,
        max_w2_lookup_vars: int = 1200,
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
            self.active_decoder = FastBitpackedMasterEqDecoder_v6(
                len(self.z_det_ids),
                z_mechs,
                bp_max_iter,
                stall_patience,
                use_master_eq_opt,
                use_dynamic_stall_stop,
                max_w2_lookup_vars,
            )
            self.active_det_ids = self.z_det_ids
        else:
            self.active_decoder = FastBitpackedMasterEqDecoder_v6(
                len(self.x_det_ids),
                x_mechs,
                bp_max_iter,
                stall_patience,
                use_master_eq_opt,
                use_dynamic_stall_stop,
                max_w2_lookup_vars,
            )
            self.active_det_ids = self.x_det_ids

    def decode_batch(self, dets_batch: np.ndarray) -> tuple[np.ndarray, dict]:
        shots = dets_batch.shape[0]
        pred_obs = np.zeros(shots, dtype=np.int32)
        counts = {"CLEAN": 0, "LOOKUP": 0, "BP": 0, "OSD0": 0, "OSD0_STALL": 0}

        active_dets = dets_batch[:, self.active_det_ids].astype(np.uint8)
        n_checks = active_dets.shape[1]

        # 全ショットのシンドローム整数キーを高速一括生成
        if n_checks <= 64:
            powers = np.uint64(1) << np.arange(n_checks, dtype=np.uint64)
            syn_ints = (active_dets.astype(np.uint64) @ powers).tolist()
        else:
            n_chunks = (n_checks + 63) // 64
            pad_len = n_chunks * 64 - n_checks
            padded = np.pad(active_dets, ((0, 0), (0, pad_len)), mode="constant") if pad_len > 0 else active_dets
            u64_bytes = np.ascontiguousarray(np.packbits(padded, axis=1, bitorder="little"))
            u64_mat = u64_bytes.view(np.uint64)
            syn_ints = []
            for row_u64 in u64_mat:
                val = 0
                for c_idx in range(n_chunks - 1, -1, -1):
                    val = (val << 64) | int(row_u64[c_idx])
                syn_ints.append(val)

        dec = self.active_decoder
        for s in range(shots):
            o_pred, mode = dec.decode(active_dets[s], syn_ints[s])
            pred_obs[s] = o_pred
            counts[mode] += 1

        return pred_obs, counts


def main():
    parser = argparse.ArgumentParser(description="CECC v6.0 (O(1) DEM辞書 + 64bitパックSIMD OSD-0) 検証")
    parser.add_argument("--lift", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--basis", choices=["Z", "X"], default="Z")
    parser.add_argument("--patience", type=int, default=6, help="動的停滞打ち切りまでの許容反復数")
    parser.add_argument("--w2-vars", type=int, default=1200, help="O(1)辞書に登録する上位故障変数数")
    parser.add_argument("--compare-v3", action="store_true", help="v3ベースライン（辞書なし・標準BP+OSD）と比較")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 102)
    print(
        f"【CECC v6.0 高速ハイブリッド適応デコーダ検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] "
        f"(L={args.lift}, {args.rounds}R, Basis {args.basis}, {args.shots:,} shots)"
    )
    print(
        "  ・アーキテクチャ: Layer1(CLEAN) + Layer2(O(1) DEM辞書) + Layer3(v4.2適応BP) + Layer4(uint64 SIMD OSD-0)"
    )
    print("=" * 102)

    for p_noise in [0.001, 0.002, 0.003]:
        exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=args.basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=args.shots, separate_observables=True)

        actual_obs = np.zeros(args.shots, dtype=np.int32)
        for k in range(dem.num_observables):
            actual_obs |= obs[:, k].astype(np.int32) << k

        t_init = time.perf_counter()
        dec_v6 = AdaptiveDecoupledStimDecoder_v6(
            dem,
            basis=args.basis,
            stall_patience=args.patience,
            use_master_eq_opt=True,
            use_dynamic_stall_stop=True,
            max_w2_lookup_vars=args.w2_vars,
        )
        dt_init = time.perf_counter() - t_init

        t0 = time.perf_counter()
        pred_v6, cnt_v6 = dec_v6.decode_batch(dets)
        dt_v6 = time.perf_counter() - t0
        err_v6 = int(np.sum(pred_v6 != actual_obs))
        ler_v6 = err_v6 / args.shots * 100.0

        print(
            f"[v6.0 Hybrid] p={p_noise*100:4.2f}% | 保持: {args.shots - err_v6:,}/{args.shots:,} "
            f"(LER: {ler_v6:5.3f}%) | 復号時間: {dt_v6:6.2f}s (辞書構築 {dt_init:.2f}s) | "
            f"[CLEAN:{cnt_v6['CLEAN']} 辞書:{cnt_v6['LOOKUP']} BP:{cnt_v6['BP']} OSD0:{cnt_v6['OSD0']} 停滞OSD0:{cnt_v6['OSD0_STALL']}]"
        )

        if args.compare_v3:
            from cecc_stim_bposd_benchmark_v3 import FastDecoupledStimDecoder

            dec_v3 = FastDecoupledStimDecoder(dem, basis=args.basis, bp_max_iter=35, bp_alpha=0.75)
            t1 = time.perf_counter()
            pred_v3, cnt_v3 = dec_v3.decode_batch(dets)
            dt_v3 = time.perf_counter() - t1
            err_v3 = int(np.sum(pred_v3 != actual_obs))
            ler_v3 = err_v3 / args.shots * 100.0
            speedup = dt_v3 / max(dt_v6, 1e-6)
            print(
                f"  └─ [v3 Original] LER: {ler_v3:5.3f}% | 時間: {dt_v3:6.2f}s | "
                f"v6.0高速化倍率: {speedup:5.2f}x [CLEAN:{cnt_v3['CLEAN']} BP:{cnt_v3['BP']} OSD0:{cnt_v3['OSD0']}]"
            )
    print("=" * 102)


if __name__ == "__main__":
    main()
