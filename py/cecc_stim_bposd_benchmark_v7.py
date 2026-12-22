import argparse
import math
import time
import numpy as np
from numba import njit, prange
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
ALPHA_KEPLER = PI / (3.0 * math.sqrt(2.0))
ZPE_LLR_SHIFT = DELTA_ZPE / LN2                                             # ~ 0.00392706


# ==============================================================================
# 2. Numba LLVM 機械語コンパイル済みコア関数群 (@njit)
# ==============================================================================
@njit(fastmath=True)
def _jit_solve_osd0(
    det_vec: np.ndarray,
    target_llr: np.ndarray,
    H_col_ptr: np.ndarray,
    H_col_rows: np.ndarray,
    obs_effects: np.ndarray,
    n_checks: int,
    n_vars: int,
) -> int:
    """
    【LLVM 機械語コンパイル済み uint64 ワード並列 GF(2) OSD-0】
    - メモリアロケーションを最小化し、64ビット整数配列上のワード単位 XOR でガウス消去を実行。
    """
    order = np.argsort(target_llr)
    n_words = (n_vars + 63) // 64
    packed = np.zeros((n_checks, n_words), dtype=np.uint64)
    rhs = det_vec.copy()

    # 列を LLR 昇順に並べ替えつつ uint64 ビット行列へ直接格納（CSR列走査）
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
        n_pivots += 1

        # ピボット行以外の該当行をワード単位で一括 XOR
        for i in range(n_checks):
            if i != r and ((packed[i, w_idx] & b_mask) != np.uint64(0)):
                for w in range(w_idx, n_words):
                    packed[i, w] ^= packed[r, w]
                rhs[i] ^= rhs[r]
        r += 1

    pred_obs = 0
    for ri in range(n_pivots):
        if rhs[ri] != 0:
            pc = pivots[ri]
            pred_obs ^= int(obs_effects[order[pc]])
    return pred_obs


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
    n_checks: int,
    n_vars: int,
    n_edges: int,
    bp_max_iter: int,
    stall_patience: int,
    use_master_eq_opt: bool,
    use_dynamic_stall_stop: bool,
    alpha_kepler: float,
) -> tuple[int, int]:
    """
    単一ショットの適応型 Min-Sum BP + OSD-0 復号（戻り値: (pred_obs, mode_code)）
    mode_code: 0=CLEAN, 1=BP, 2=OSD0, 3=OSD0_STALL
    """
    init_syn_weight = 0
    for i in range(n_checks):
        init_syn_weight += int(det_vec[i])
    if init_syn_weight == 0:
        return 0, 0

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
        if use_master_eq_opt:
            alpha = alpha_kepler if it < anneal_switch else 0.85
        else:
            alpha = 0.75

        # 1. Check-to-Variable (C2V) CSR高速走査（アロケーションゼロ）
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

        # 2. Variable-to-Check (V2C) & 事後 LLR 更新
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

        # 3. 残差シンドローム計算（CSR列走査）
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
            return pred_obs, 1

        # 単調減衰条件 K(d,g) > 0 に基づく動的停滞監視
        if res_weight < min_residual_syn:
            min_residual_syn = res_weight
            for v in range(n_vars):
                best_llr[v] = post_llr[v]
            stall_counter = 0
        else:
            stall_counter += 1

        if (
            use_master_eq_opt
            and use_dynamic_stall_stop
            and it >= 6
            and stall_counter >= stall_patience
        ):
            early_stopped = True
            break

    # 4. OSD-0 フォールバック
    target_llr = best_llr if use_master_eq_opt else post_llr
    pred_obs = _jit_solve_osd0(
        det_vec, target_llr, H_col_ptr, H_col_rows, obs_effects, n_checks, n_vars
    )
    mode_code = 3 if early_stopped else 2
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
    n_checks: int,
    n_vars: int,
    n_edges: int,
    bp_max_iter: int,
    stall_patience: int,
    use_master_eq_opt: bool,
    use_dynamic_stall_stop: bool,
    alpha_kepler: float,
) -> tuple[np.ndarray, np.ndarray]:
    """全ショットを CPU 全コアで並列実行するトップレベル @njit 関数"""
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
            n_checks,
            n_vars,
            n_edges,
            bp_max_iter,
            stall_patience,
            use_master_eq_opt,
            use_dynamic_stall_stop,
            alpha_kepler,
        )
        pred_obs[s] = o_pred
        modes[s] = m_code

    return pred_obs, modes


# ==============================================================================
# 3. デコーダラッパークラス & ベンチマーク
# ==============================================================================
class NumbaMasterEqStimDecoder_v7:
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
        self.bp_max_iter = bp_max_iter
        self.stall_patience = stall_patience
        self.use_master_eq_opt = use_master_eq_opt
        self.use_dynamic_stall_stop = use_dynamic_stall_stop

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
            self._build_csr_structures(len(self.z_det_ids), z_mechs)
        else:
            self.active_det_ids = self.x_det_ids
            self._build_csr_structures(len(self.x_det_ids), x_mechs)

    def _build_csr_structures(self, n_checks: int, mech_dict: dict[tuple[int, ...], list]):
        self.n_checks = n_checks
        items = list(mech_dict.items())
        self.n_vars = len(items)

        probs = np.zeros(self.n_vars, dtype=np.float64)
        det_weights = np.zeros(self.n_vars, dtype=np.float64)
        self.obs_effects = np.zeros(self.n_vars, dtype=np.uint8)

        # 列優先 CSR (H_col_ptr, H_col_rows) とエッジ一覧の構築
        col_rows_list: list[int] = []
        self.H_col_ptr = np.zeros(self.n_vars + 1, dtype=np.int32)
        check_edge_buckets: list[list[int]] = [[] for _ in range(n_checks)]
        var_edge_buckets: list[list[int]] = [[] for _ in range(self.n_vars)]
        edge_vars: list[int] = []

        edge_id = 0
        for j, (dets, (p_val, o_mask)) in enumerate(items):
            probs[j] = np.clip(p_val, 1e-8, 0.49)
            self.obs_effects[j] = o_mask
            det_weights[j] = float(len(dets))
            for d_id in dets:
                col_rows_list.append(d_id)
                check_edge_buckets[d_id].append(edge_id)
                var_edge_buckets[j].append(edge_id)
                edge_vars.append(j)
                edge_id += 1
            self.H_col_ptr[j + 1] = len(col_rows_list)

        self.H_col_rows = np.array(col_rows_list, dtype=np.int32)
        self.n_edges = edge_id
        self.check_vars = np.array(edge_vars, dtype=np.int32)

        # 行優先 CSR (check_ptr, check_edges)
        self.check_ptr = np.zeros(n_checks + 1, dtype=np.int32)
        flat_ce: list[int] = []
        for c in range(n_checks):
            flat_ce.extend(check_edge_buckets[c])
            self.check_ptr[c + 1] = len(flat_ce)
        self.check_edges = np.array(flat_ce, dtype=np.int32)

        # 変数優先 CSR (var_ptr, var_edges)
        self.var_ptr = np.zeros(self.n_vars + 1, dtype=np.int32)
        flat_ve: list[int] = []
        for v in range(self.n_vars):
            flat_ve.extend(var_edge_buckets[v])
            self.var_ptr[v + 1] = len(flat_ve)
        self.var_edges = np.array(flat_ve, dtype=np.int32)

        # Master Equation M-1 繰り込み事前 LLR
        base_llr = np.log((1.0 - probs) / probs)
        if self.use_master_eq_opt:
            density_scale = max(1.0, (self.n_vars / max(1, self.n_checks)) / 4.0)
            self.prior_llr = base_llr - (ZPE_LLR_SHIFT * density_scale) * (det_weights - 2.0)
        else:
            self.prior_llr = base_llr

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
            self.n_checks,
            self.n_vars,
            self.n_edges,
            self.bp_max_iter,
            self.stall_patience,
            self.use_master_eq_opt,
            self.use_dynamic_stall_stop,
            ALPHA_KEPLER,
        )
        counts = {
            "CLEAN": int(np.sum(modes == 0)),
            "BP": int(np.sum(modes == 1)),
            "OSD0": int(np.sum(modes == 2)),
            "OSD0_STALL": int(np.sum(modes == 3)),
        }
        return pred_obs, counts


def main():
    parser = argparse.ArgumentParser(description="CECC v7.0 Numba JIT (@njit + 並列SIMD) 超高速検証")
    parser.add_argument("--lift", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=10000)
    parser.add_argument("--basis", choices=["Z", "X"], default="Z")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--compare-v3", action="store_true", help="v3 Pythonベースラインと比較")
    args = parser.parse_args()

    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift, bp_max_iter=35, bp_alpha=0.75)
    print("=" * 102)
    print(
        f"【CECC v7.0 Numba LLVM 機械語コンパイル並列検証】 [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]] "
        f"(L={args.lift}, {args.rounds}R, Basis {args.basis}, {args.shots:,} shots)"
    )
    print("  ・アーキテクチャ: CSR ゼロアロケーション Min-Sum BP + uint64 ワード並列 OSD-0 (@njit parallel=True)")
    print("=" * 102)

    # 初回 JIT コンパイルのウォームアップ（2ショットだけ先にコンパイルさせる）
    t_jit = time.perf_counter()
    exp_w = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=0.001)
    dem_w = stim.Circuit(exp_w.generate_stim_circuit_text(basis=args.basis)).detector_error_model(decompose_errors=False)
    dec_w = NumbaMasterEqStimDecoder_v7(dem_w, basis=args.basis, stall_patience=args.patience)
    dec_w.decode_batch(np.zeros((2, dem_w.num_detectors), dtype=np.uint8))
    print(f"  ・Numba LLVM JIT コンパイル完了時間: {time.perf_counter() - t_jit:.2f} 秒\n")

    for p_noise in [0.001, 0.002, 0.003, 0.004, 0.005, 0.006]:
        exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=p_noise)
        circuit = stim.Circuit(exporter.generate_stim_circuit_text(basis=args.basis))
        dem = circuit.detector_error_model(decompose_errors=False)

        sampler = circuit.compile_detector_sampler(seed=2026)
        dets, obs = sampler.sample(shots=args.shots, separate_observables=True)

        actual_obs = np.zeros(args.shots, dtype=np.int32)
        for k in range(dem.num_observables):
            actual_obs |= obs[:, k].astype(np.int32) << k

        dec_v7 = NumbaMasterEqStimDecoder_v7(
            dem,
            basis=args.basis,
            stall_patience=args.patience,
            use_master_eq_opt=True,
            use_dynamic_stall_stop=True,
        )
        t0 = time.perf_counter()
        pred_v7, cnt_v7 = dec_v7.decode_batch(dets)
        dt_v7 = time.perf_counter() - t0
        err_v7 = int(np.sum(pred_v7 != actual_obs))
        ler_v7 = err_v7 / args.shots * 100.0

        print(
            f"[v7.0 NumbaJIT] p={p_noise*100:4.2f}% | 保持: {args.shots - err_v7:,}/{args.shots:,} "
            f"(LER: {ler_v7:5.3f}%) | 復号時間: {dt_v7:6.3f}s ({args.shots / max(dt_v7, 1e-6):,.0f} shots/s) | "
            f"[CLEAN:{cnt_v7['CLEAN']} BP:{cnt_v7['BP']} OSD0:{cnt_v7['OSD0']} 停滞OSD0:{cnt_v7['OSD0_STALL']}]"
        )

        if args.compare_v3:
            from cecc_stim_bposd_benchmark_v3 import FastDecoupledStimDecoder

            dec_v3 = FastDecoupledStimDecoder(dem, basis=args.basis, bp_max_iter=35, bp_alpha=0.75)
            t1 = time.perf_counter()
            pred_v3, cnt_v3 = dec_v3.decode_batch(dets)
            dt_v3 = time.perf_counter() - t1
            err_v3 = int(np.sum(pred_v3 != actual_obs))
            ler_v3 = err_v3 / args.shots * 100.0
            speedup = dt_v3 / max(dt_v7, 1e-6)
            print(
                f"  └─ [v3 Python ] LER: {ler_v3:5.3f}% | 時間: {dt_v3:6.2f}s | "
                f"v7.0高速化倍率: {speedup:6.1f}x [CLEAN:{cnt_v3['CLEAN']} BP:{cnt_v3['BP']} OSD0:{cnt_v3['OSD0']}]"
            )
    print("=" * 102)


if __name__ == "__main__":
    main()
