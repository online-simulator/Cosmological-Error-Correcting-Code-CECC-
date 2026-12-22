import argparse
import csv
import math
import time
import numpy as np
from numba import njit, prange
from scipy.special import gamma, zeta
import stim

from cecc_export_stim import CECCStimExporter
from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

# ==============================================================================
# 1. 第一原理定数（master.md 第1章 & Beal_Pillai.md & CECC 仕様書 完全統合）
# ==============================================================================
PI = math.pi
E = math.e
LN2 = math.log(2.0)
LOG2_E = 1.0 / LN2
EULER_GAMMA = 0.5772156649015329
D_BOSON = 24                                        # リーチ格子次元 d_Boson = 24
SYM_KLEIN = 168                                     # クライン四次曲線自己同型群位数 168

def _xi_adelic(s: float) -> float:
    return (PI ** (-s / 2.0)) * float(gamma(s / 2.0)) * float(zeta(s))

XI_DIGITAL = _xi_adelic(LOG2_E)
XI_ANALOG = _xi_adelic(2.0)

DS0 = math.log2(1.0 + 1.0 / XI_DIGITAL) - math.log2(1.0 + 1.0 / XI_ANALOG)  # ~ -0.83667323
ZPE = -DS0 * LN2                                                            # ~ 0.57993769
DELTA_ZPE = ZPE - EULER_GAMMA                                               # ~ 0.00272203
C_K = math.log10(E) / (2.0 - LOG2_E)

# master.md 第1.3節: アデール情報剛性定数 κ_adelic ~ 2.60799810 と次元縮退比 10/4 = 2.5
KAPPA_ADELIC = (4.0 * C_K * ZPE) / LN2
DELTA_KAPPA = KAPPA_ADELIC - 2.5                                            # ~ 0.10799810

# ケプラー変換比 α_Kepler ~ 0.74048 & アデール剛性比 2.5 / κ_adelic ~ 0.95859
ALPHA_KEPLER = PI / (3.0 * math.sqrt(2.0))
ALPHA_STIFFNESS = 2.5 / KAPPA_ADELIC
# 前半(α_Kepler) -> 後半(√(α_Kepler * α_stiffness) ~ 0.8425) の純粋第一原理アニーリング
ALPHA_PHASE2 = math.sqrt(ALPHA_KEPLER * ALPHA_STIFFNESS)
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706

# ==============================================================================
# 2. Numba LLVM 機械語コンパイル済みコア関数群 (@njit)
# ==============================================================================
@njit(fastmath=True)
def _jit_binary_search_dict(
    syn_words: np.ndarray,
    dict_keys: np.ndarray,
    dict_vals: np.ndarray,
    n_words_syn: int,
) -> int:
    """
    ソート済み 64ビット整数キー配列に対する O(log M) 二分探索（Numba並列完全対応）
    ヒットした場合は観測量フリップマスク (>= 0)、ミスの場合は -1 を返す。
    """
    n_entries = dict_keys.shape[0]
    if n_entries == 0:
        return -1

    lo = 0
    hi = n_entries - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        cmp = 0
        # 上位ワードから辞書順比較
        for w in range(n_words_syn - 1, -1, -1):
            a = syn_words[w]
            b = dict_keys[mid, w]
            if a < b:
                cmp = -1
                break
            elif a > b:
                cmp = 1
                break
        if cmp == 0:
            return int(dict_vals[mid])
        elif cmp < 0:
            hi = mid - 1
        else:
            lo = mid + 1
    return -1

@njit(fastmath=True)
def _jit_solve_osd(
    det_vec: np.ndarray,
    target_llr: np.ndarray,
    H_col_ptr: np.ndarray,
    H_col_rows: np.ndarray,
    obs_effects: np.ndarray,
    n_checks: int,
    n_vars: int,
    osd_order: int,
) -> int:
    """
    【LLVM 機械語コンパイル済み uint64 ワード並列 GF(2) OSD-0 / OSD-1】
    - osd_order == 0: 標準 OSD-0（自由列をすべて 0 とする最小重み基底解）
    - osd_order == 1: 自由列のうち信頼度 |LLR| が低い上位 24列(d_Boson)の1ビット反転を探索し、
                      全エラーハミング重みが最小となる解を選択する。
    """
    order = np.argsort(target_llr)
    n_words = (n_vars + 63) // 64
    packed = np.zeros((n_checks, n_words), dtype=np.uint64)
    rhs = det_vec.copy()

    for j in range(n_vars):
        orig_c = order[j]
        w_idx = j >> 6
        b_mask = np.uint64(1) << np.uint64(j & 63)
        start = H_col_ptr[orig_c]
        end = H_col_ptr[orig_c + 1]
        for idx in range(start, end):
            r_id = H_col_rows[idx]
            packed[r_id, w_idx] |= b_mask

    pivots = np.empty(n_checks, dtype=np.int32)
    is_pivot_col = np.zeros(n_vars, dtype=np.uint8)
    n_pivots = 0
    r = 0

    for c in range(n_vars):
        if r >= n_checks:
            break
        w_idx = c >> 6
        b_mask = np.uint64(1) << np.uint64(c & 63)

        p = -1
        for i in range(r, n_checks):
            if (packed[i, w_idx] & b_mask) != np.uint64(0):
                p = i
                break
        if p == -1:
            continue

        if p != r:
            for w in range(n_words):
                tmp = packed[r, w]
                packed[r, w] = packed[p, w]
                packed[p, w] = tmp
            tmp_rhs = rhs[r]
            rhs[r] = rhs[p]
            rhs[p] = tmp_rhs

        pivots[n_pivots] = c
        is_pivot_col[c] = 1
        n_pivots += 1

        for i in range(n_checks):
            if i != r and ((packed[i, w_idx] & b_mask) != np.uint64(0)):
                for w in range(w_idx, n_words):
                    packed[i, w] ^= packed[r, w]
                rhs[i] ^= rhs[r]
        r += 1

    # OSD-0 基底解の評価
    best_obs = 0
    best_weight = 0
    for ri in range(n_pivots):
        if rhs[ri] != 0:
            pc = pivots[ri]
            best_obs ^= int(obs_effects[order[pc]])
            best_weight += 1

    # OSD-1: 自由列の上位 d_Boson (24列) に対する1ビット反転探索
    if osd_order >= 1:
        checked_free = 0
        for fc in range(n_vars):
            if is_pivot_col[fc] == 0:
                w_idx = fc >> 6
                b_mask = np.uint64(1) << np.uint64(fc & 63)
                cand_weight = 1
                cand_obs = int(obs_effects[order[fc]])
                for ri in range(n_pivots):
                    bit_val = 1 if (packed[ri, w_idx] & b_mask) != np.uint64(0) else 0
                    if (rhs[ri] ^ bit_val) != 0:
                        cand_weight += 1
                        cand_obs ^= int(obs_effects[order[pivots[ri]]])
                if cand_weight < best_weight:
                    best_weight = cand_weight
                    best_obs = cand_obs
                checked_free += 1
                if checked_free >= D_BOSON:
                    break

    return best_obs

@njit(fastmath=True)
def _jit_decode_single_shot(
    det_vec: np.ndarray,
    prior_llr: np.ndarray,
    check_ptr: np.ndarray,
    check_edges: np.ndarray,
    check_vars: np.ndarray,
    var_ptr: np.ndarray,
    var_edges: np.ndarray,
    H_col_ptr: np.ndarray,
    H_col_rows: np.ndarray,
    obs_effects: np.ndarray,
    dict_keys: np.ndarray,
    dict_vals: np.ndarray,
    n_checks: int,
    n_vars: int,
    n_edges: int,
    bp_max_iter: int,
    stall_patience: int,
    osd_order: int,
    alpha_kepler: float,
    alpha_phase2: float,
) -> tuple[int, int]:
    """
    4層ハイブリッド復号（mode_code: 0=CLEAN, 1=LOOKUP, 2=BP, 3=OSD, 4=OSD_STALL）
    """
    init_syn_weight = 0
    for i in range(n_checks):
        init_syn_weight += int(det_vec[i])
    if init_syn_weight == 0:
        return 0, 0

    # Layer 2: O(log M) バイナリサーチ DEM 辞書照合（低重み故障の即時解決）
    if dict_keys.shape[0] > 0:
        n_words_syn = (n_checks + 63) // 64
        syn_words = np.zeros(n_words_syn, dtype=np.uint64)
        for i in range(n_checks):
            if det_vec[i] != 0:
                syn_words[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        hit_obs = _jit_binary_search_dict(syn_words, dict_keys, dict_vals, n_words_syn)
        if hit_obs >= 0:
            return hit_obs, 1

    # Layer 3: 第一原理 2段階正規化 Min-Sum BP + 動的停滞監視
    v2c = np.empty(n_edges, dtype=np.float64)
    for e in range(n_edges):
        v2c[e] = prior_llr[check_vars[e]]
    c2v = np.zeros(n_edges, dtype=np.float64)

    post_llr = prior_llr.copy()
    best_llr = prior_llr.copy()
    min_residual_syn = init_syn_weight
    stall_counter = 0
    early_stopped = False
    anneal_switch = bp_max_iter // 2
    res_syn = np.empty(n_checks, dtype=np.uint8)

    for it in range(bp_max_iter):
        alpha = alpha_kepler if it < anneal_switch else alpha_phase2

        for c in range(n_checks):
            start = check_ptr[c]
            end = check_ptr[c + 1]
            total_sign = -1.0 if det_vec[c] != 0 else 1.0
            min1 = 1e18
            min2 = 1e18
            min1_e = -1

            for idx in range(start, end):
                e = check_edges[idx]
                val = v2c[e]
                if val < 0.0:
                    total_sign = -total_sign
                    aval = -val
                else:
                    aval = val

                if aval < min1:
                    min2 = min1
                    min1 = aval
                    min1_e = e
                elif aval < min2:
                    min2 = aval

            for idx in range(start, end):
                e = check_edges[idx]
                val = v2c[e]
                sgn = -total_sign if val < 0.0 else total_sign
                mag = min2 if e == min1_e else min1
                c2v[e] = alpha * sgn * mag

        for v in range(n_vars):
            start = var_ptr[v]
            end = var_ptr[v + 1]
            s_llr = prior_llr[v]
            for idx in range(start, end):
                s_llr += c2v[var_edges[idx]]
            post_llr[v] = s_llr
            for idx in range(start, end):
                e = var_edges[idx]
                v2c[e] = s_llr - c2v[e]

        for c in range(n_checks):
            res_syn[c] = det_vec[c]
        for v in range(n_vars):
            if post_llr[v] < 0.0:
                c_start = H_col_ptr[v]
                c_end = H_col_ptr[v + 1]
                for idx in range(c_start, c_end):
                    res_syn[H_col_rows[idx]] ^= 1

        res_weight = 0
        for c in range(n_checks):
            res_weight += int(res_syn[c])

        if res_weight == 0:
            pred_obs = 0
            for v in range(n_vars):
                if post_llr[v] < 0.0:
                    pred_obs ^= int(obs_effects[v])
            return pred_obs, 2

        if res_weight < min_residual_syn:
            min_residual_syn = res_weight
            for v in range(n_vars):
                best_llr[v] = post_llr[v]
            stall_counter = 0
        else:
            stall_counter += 1

        if it >= 6 and stall_counter >= stall_patience:
            early_stopped = True
            break

    # Layer 4: uint64 SIMD OSD-0 / OSD-1 フォールバック
    pred_obs = _jit_solve_osd(
        det_vec, best_llr, H_col_ptr, H_col_rows, obs_effects, n_checks, n_vars, osd_order
    )
    mode_code = 4 if early_stopped else 3
    return pred_obs, mode_code


@njit(parallel=True, fastmath=True)
def _jit_decode_batch_parallel(
    active_dets: np.ndarray,
    prior_llr: np.ndarray,
    check_ptr: np.ndarray,
    check_edges: np.ndarray,
    check_vars: np.ndarray,
    var_ptr: np.ndarray,
    var_edges: np.ndarray,
    H_col_ptr: np.ndarray,
    H_col_rows: np.ndarray,
    obs_effects: np.ndarray,
    dict_keys: np.ndarray,
    dict_vals: np.ndarray,
    n_checks: int,
    n_vars: int,
    n_edges: int,
    bp_max_iter: int,
    stall_patience: int,
    osd_order: int,
    alpha_kepler: float,
    alpha_phase2: float,
) -> tuple[np.ndarray, np.ndarray]:
    shots = active_dets.shape[0]
    pred_obs = np.zeros(shots, dtype=np.int32)
    modes = np.zeros(shots, dtype=np.int32)

    for s in prange(shots):
        o_pred, m_code = _jit_decode_single_shot(
            active_dets[s],
            prior_llr,
            check_ptr,
            check_edges,
            check_vars,
            var_ptr,
            var_edges,
            H_col_ptr,
            H_col_rows,
            obs_effects,
            dict_keys,
            dict_vals,
            n_checks,
            n_vars,
            n_edges,
            bp_max_iter,
            stall_patience,
            osd_order,
            alpha_kepler,
            alpha_phase2,
        )
        pred_obs[s] = o_pred
        modes[s] = m_code

    return pred_obs, modes


# ==============================================================================
# 3. デコーダラッパークラス（ホログラフィック 1:5 辞書 ＋ 動的停滞調整 ＋ OSD-1）
# ==============================================================================
class NumbaMasterEqStimDecoder_v71:
    def __init__(
        self,
        dem: stim.DetectorErrorModel,
        basis: str = "Z",
        lift_size: int = 48,
        bp_max_iter: int = 35,
        osd_order: int = 1,
        enable_dict: bool = True,
    ):
        self.basis = basis
        self.bp_max_iter = bp_max_iter
        self.osd_order = osd_order
        # クライン周期対数スケーリングによる動的停滞許容値 (L=48 -> 6, L=168 -> 8)
        self.stall_patience = max(6, int(round(6.0 * math.log(max(lift_size, 12)) / math.log(48.0))))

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
            self.active_det_ids = self.z_det_ids
            self._build_structures(len(self.z_det_ids), z_mechs, enable_dict)
        else:
            self.active_det_ids = self.x_det_ids
            self._build_structures(len(self.x_det_ids), x_mechs, enable_dict)

    def _build_structures(self, n_checks: int, mech_dict: dict[tuple[int, ...], list], enable_dict: bool):
        self.n_checks = n_checks
        # 確率降順ソート（上位 1/6 ホログラフィックコア抽出のため）
        items = sorted(mech_dict.items(), key=lambda kv: kv[1][0], reverse=True)
        self.n_vars = len(items)

        probs = np.zeros(self.n_vars, dtype=np.float64)
        det_weights = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        col_rows_list: list[int] = []
        self.H_col_ptr = np.zeros(self.n_vars + 1, dtype=np.int32)
        check_edge_buckets: list[list[int]] = [[] for _ in range(n_checks)]
        var_edge_buckets: list[list[int]] = [[] for _ in range(self.n_vars)]
        edge_vars: list[int] = []
        col_syns: list[int] = []

        edge_id = 0
        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            det_weights[j] = float(len(dets))
            syn_int = 0
            for d_id in dets:
                col_rows_list.append(d_id)
                check_edge_buckets[d_id].append(edge_id)
                var_edge_buckets[j].append(edge_id)
                edge_vars.append(j)
                edge_id += 1
                syn_int |= 1 << int(d_id)
            col_syns.append(syn_int)
            self.H_col_ptr[j + 1] = len(col_rows_list)

        self.H_col_rows = np.array(col_rows_list, dtype=np.int32)
        self.n_edges = edge_id
        self.check_vars = np.array(edge_vars, dtype=np.int32)

        self.check_ptr = np.zeros(n_checks + 1, dtype=np.int32)
        flat_ce: list[int] = []
        for c in range(n_checks):
            flat_ce.extend(check_edge_buckets[c])
            self.check_ptr[c + 1] = len(flat_ce)
        self.check_edges = np.array(flat_ce, dtype=np.int32)

        self.var_ptr = np.zeros(self.n_vars + 1, dtype=np.int32)
        flat_ve: list[int] = []
        for v in range(self.n_vars):
            flat_ve.extend(var_edge_buckets[v])
            self.var_ptr[v + 1] = len(flat_ve)
        self.var_edges = np.array(flat_ve, dtype=np.int32)

        base_llr = np.log((1.0 - probs) / probs)
        density_scale = max(1.0, (self.n_vars / max(1, self.n_checks)) / 4.0)
        self.prior_llr = base_llr - (ZPE_LLR_SHIFT * density_scale) * (det_weights - 2.0)

        # ホログラフィック 1:5 分配則に基づくソート済み uint64 辞書配列の構築
        n_words_syn = (n_checks + 63) // 64
        if not enable_dict or self.n_vars == 0:
            self.dict_keys = np.zeros((0, n_words_syn), dtype=np.uint64)
            self.dict_vals = np.zeros(0, dtype=np.uint8)
            return

        best_prob: dict[int, float] = {0: 1.0}
        table: dict[int, int] = {}

        # Weight-1 全数登録
        for j, s1 in enumerate(col_syns):
            if s1 == 0:
                continue
            p1 = float(probs[j])
            if s1 not in best_prob or p1 > best_prob[s1]:
                best_prob[s1] = p1
                table[s1] = int(self.obs_effects[j])

        # Weight-2 コア登録（全体の 1/6 をリーチ格子 24 の倍数に正規化、最大 768 変数）
        n_core_w2 = min(self.n_vars, 768, max(D_BOSON, ((self.n_vars // 6 + 23) // 24) * 24))
        for j1 in range(n_core_w2):
            s1 = col_syns[j1]
            p1 = float(probs[j1])
            o1 = int(self.obs_effects[j1])
            for j2 in range(j1 + 1, n_core_w2):
                s12 = s1 ^ col_syns[j2]
                if s12 == 0:
                    continue
                p12 = p1 * float(probs[j2])
                if s12 not in best_prob or p12 > best_prob[s12]:
                    best_prob[s12] = p12
                    table[s12] = o1 ^ int(self.obs_effects[j2])

        sorted_syns = sorted(table.keys())
        n_entries = len(sorted_syns)
        self.dict_keys = np.zeros((n_entries, n_words_syn), dtype=np.uint64)
        self.dict_vals = np.zeros(n_entries, dtype=np.uint8)

        mask64 = (1 << 64) - 1
        for idx, s_val in enumerate(sorted_syns):
            self.dict_vals[idx] = table[s_val]
            tmp = s_val
            for w in range(n_words_syn):
                self.dict_keys[idx, w] = np.uint64(tmp & mask64)
                tmp >>= 64

    def decode_batch(self, dets_batch: np.ndarray) -> tuple[np.ndarray, dict]:
        active_dets = np.ascontiguousarray(dets_batch[:, self.active_det_ids], dtype=np.uint8)
        pred_obs, modes = _jit_decode_batch_parallel(
            active_dets,
            self.prior_llr,
            self.check_ptr,
            self.check_edges,
            self.check_vars,
            self.var_ptr,
            self.var_edges,
            self.H_col_ptr,
            self.H_col_rows,
            self.obs_effects,
            self.dict_keys,
            self.dict_vals,
            self.n_checks,
            self.n_vars,
            self.n_edges,
            self.bp_max_iter,
            self.stall_patience,
            self.osd_order,
            ALPHA_KEPLER,
            ALPHA_PHASE2,
        )
        counts = {
            "CLEAN": int(np.sum(modes == 0)),
            "LOOKUP": int(np.sum(modes == 1)),
            "BP": int(np.sum(modes == 2)),
            "OSD": int(np.sum(modes == 3)),
            "OSD_STALL": int(np.sum(modes == 4)),
        }
        return pred_obs, counts


# ==============================================================================
# 4. 単一スケール & 3刻み網羅スイープ対応 CLI
# ==============================================================================
def run_benchmark_for_lift(
    lift_val: int,
    rounds: int,
    shots: int,
    basis: str,
    p_list: list[float],
    osd_order: int,
    csv_writer=None,
):
    qcecc = QuantumCECC_BP_OSD(lift_size=lift_val, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 106)
    print(
        f"【CECC v7.1 第一原理統合・Numba並列検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] "
        f"(L={lift_val}, {rounds}R, Basis {basis}, {shots:,} shots, OSD-{osd_order})"
    )
    print("=" * 106)

    for p_noise in p_list:
        exporter = CECCStimExporter(qcecc, num_rounds=rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=shots, separate_observables=True)

        actual_obs = np.zeros(shots, dtype=np.int32)
        for k in range(dem.num_observables):
            actual_obs |= obs[:, k].astype(np.int32) << k

        dec = NumbaMasterEqStimDecoder_v71(dem, basis=basis, lift_size=lift_val, osd_order=osd_order)
        t0 = time.perf_counter()
        pred, cnt = dec.decode_batch(dets)
        dt = time.perf_counter() - t0
        err = int(np.sum(pred != actual_obs))
        ler = err / shots * 100.0
        sps = shots / max(dt, 1e-6)

        print(
            f"[v7.1 Numba] p={p_noise*100:4.2f}% | 保持: {shots - err:,}/{shots:,} "
            f"(LER: {ler:6.3f}%) | 時間: {dt:6.3f}s ({sps:7,.0f} shots/s) | "
            f"[CLEAN:{cnt['CLEAN']} 辞書:{cnt['LOOKUP']} BP:{cnt['BP']} OSD:{cnt['OSD']} 停滞OSD:{cnt['OSD_STALL']}]"
        )
        if csv_writer is not None:
            csv_writer.writerow([
                lift_val, qcecc.n_qubits, qcecc.k_logical, qcecc.est_distance,
                basis, round(p_noise * 100, 3), shots, shots - err, round(ler, 5),
                round(dt, 4), round(sps, 1),
                cnt["CLEAN"], cnt["LOOKUP"], cnt["BP"], cnt["OSD"], cnt["OSD_STALL"],
            ])


def main():
    parser = argparse.ArgumentParser(description="CECC v7.1 第一原理統合・Numba並列 & 3刻みスイープ検証")
    parser.add_argument("--lift", type=int, default=48, help="単一検証時のリフト周期 L")
    parser.add_argument(
        "--lift-sweep",
        type=int,
        nargs=3,
        metavar=("START", "END", "STEP"),
        help="一括スイープ実行 (例: --lift-sweep 3 168 3)",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=2000)
    parser.add_argument("--basis", choices=["Z", "X", "BOTH"], default="Z")
    parser.add_argument("--osd-order", type=int, choices=[0, 1], default=1, help="OSD探索次数 (0 または 1)")
    parser.add_argument(
        "--p-list",
        type=float,
        nargs="+",
        default=[0.001, 0.002, 0.003],
        help="物理エラー率リスト",
    )
    parser.add_argument("--csv-out", default=None, help="結果を保存するCSVファイルパス")
    args = parser.parse_args()

    # 初回 JIT コンパイルのウォームアップ（1回のみ実行）
    t_jit = time.perf_counter()
    q_w = QuantumCECC_BP_OSD(lift_size=12, bp_max_iter=35, bp_alpha=0.75)
    dem_w = stim.Circuit(
        CECCStimExporter(q_w, num_rounds=args.rounds, p_noise=0.001).generate_stim_circuit_text(basis="Z")
    ).detector_error_model(decompose_errors=False)
    dec_w = NumbaMasterEqStimDecoder_v71(dem_w, basis="Z", lift_size=12, osd_order=args.osd_order)
    dec_w.decode_batch(np.zeros((2, dem_w.num_detectors), dtype=np.uint8))
    print(
        f"[Numba LLVM JIT コンパイル完了: {time.perf_counter() - t_jit:.2f} 秒 | "
        f"α_Kepler={ALPHA_KEPLER:.5f}, α_phase2={ALPHA_PHASE2:.5f}]\n"
    )

    if args.lift_sweep:
        lifts = list(range(args.lift_sweep[0], args.lift_sweep[1] + 1, args.lift_sweep[2]))
    else:
        lifts = [args.lift]

    bases = ["Z", "X"] if args.basis == "BOTH" else [args.basis]

    csv_file = open(args.csv_out, "w", newline="", encoding="utf-8") if args.csv_out else None
    csv_writer = csv.writer(csv_file) if csv_file else None
    if csv_writer:
        csv_writer.writerow([
            "L", "n", "k", "d_est", "basis", "p_pct", "shots", "retained", "ler_pct",
            "time_s", "shots_per_s", "CLEAN", "LOOKUP", "BP", "OSD", "OSD_STALL",
        ])

    try:
        for b in bases:
            for l_val in lifts:
                run_benchmark_for_lift(l_val, args.rounds, args.shots, b, args.p_list, args.osd_order, csv_writer)
                if csv_file:
                    csv_file.flush()
    finally:
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
