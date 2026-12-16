import time
import numpy as np


class QuantumCECC_BP_OSD:
    """
    【Quantum CECC BP+OSD (v3.0): 量子LDPC標準 Min-Sum BP + OSD-0 デコーダ搭載版】
    - 第1・2層: O(1) シンドローム辞書 + Meet-in-the-Middle (Weight-1〜3 即時解決)
    - 第3層: Normalized Min-Sum Belief Propagation (高速確率伝搬)
             + LLR信頼度順 Ordered Statistics Decoding (OSD-0) フォールバック
    """

    def __init__(self, lift_size: int = 168, bp_max_iter: int = 30, bp_alpha: float = 0.8):
        self.L = lift_size
        self.bp_max_iter = bp_max_iter
        self.bp_alpha = bp_alpha

        self.H_X, self.H_Z, self.L_X, self.L_Z, self.est_distance = self._build_optimized_qldpc(self.L)
        self.n_qubits = self.H_X.shape[1]
        self.k_logical = self.L_X.shape[0]

        if not np.all((self.H_X @ self.H_Z.T) % 2 == 0):
            raise RuntimeError("Symplectic orthogonality failed!")

        # ビットマスク事前計算
        self.H_Z_col_masks = self._cols_to_bitmasks(self.H_Z)
        self.H_X_col_masks = self._cols_to_bitmasks(self.H_X)
        self.L_Z_row_masks = self._rows_to_bitmasks(self.L_Z)
        self.L_X_row_masks = self._rows_to_bitmasks(self.L_X)

        # 高速 O(1) 辞書 (Weight-1 & 2)
        self.table_X = self._build_lookup_table(self.H_Z_col_masks, max_weight=2)
        self.table_Z = self._build_lookup_table(self.H_X_col_masks, max_weight=2)

        # BP 用の疎グラフ（タナーグラフ）エッジ構造の事前構築
        self.tanner_X = self._build_tanner_graph(self.H_Z)  # Xエラー復号用 (H_Z)
        self.tanner_Z = self._build_tanner_graph(self.H_X)  # Zエラー復号用 (H_X)

    @staticmethod
    def _circulant_matrix(L: int, shifts: list[int]) -> np.ndarray:
        mat = np.zeros((L, L), dtype=np.uint8)
        idx = np.arange(L)
        for s in shifts:
            mat[idx, (idx + s) % L] ^= 1
        return mat

    @staticmethod
    def _gf2_rank(M: np.ndarray) -> int:
        A = M.copy()
        nrows, ncols = A.shape
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            piv = np.flatnonzero(A[r:, c])
            if len(piv) == 0:
                continue
            p = int(piv[0]) + r
            if p != r:
                A[[r, p]] = A[[p, r]]
            targets = np.flatnonzero(A[:, c])
            targets = targets[targets != r]
            A[targets] ^= A[r]
            r += 1
        return r

    @staticmethod
    def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
        A = M.copy()
        nrows, ncols = A.shape
        pivots = []
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            piv = np.flatnonzero(A[r:, c])
            if len(piv) == 0:
                continue
            p = int(piv[0]) + r
            if p != r:
                A[[r, p]] = A[[p, r]]
            pivots.append(c)
            targets = np.flatnonzero(A[:, c])
            targets = targets[targets != r]
            A[targets] ^= A[r]
            r += 1

        piv_set = set(pivots)
        free_cols = [c for c in range(ncols) if c not in piv_set]
        basis = np.zeros((len(free_cols), ncols), dtype=np.uint8)
        for idx, fc in enumerate(free_cols):
            basis[idx, fc] = 1
            for ri, pc in enumerate(pivots):
                basis[idx, pc] = A[ri, fc]
        return basis

    def _extract_logicals_and_distance(self, HX: np.ndarray, HZ: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, int]:
        ker_Z = self._gf2_nullspace(HZ)
        ker_Z = ker_Z[np.argsort(np.sum(ker_Z, axis=1))]

        L_X_list = []
        base_X = HX.copy()
        cur_rank = self._gf2_rank(base_X)
        for vec in ker_Z:
            cand = np.vstack([base_X, vec])
            new_rank = self._gf2_rank(cand)
            if new_rank > cur_rank:
                L_X_list.append(vec)
                base_X = cand
                cur_rank = new_rank
                if len(L_X_list) == k:
                    break

        ker_X = self._gf2_nullspace(HX)
        ker_X = ker_X[np.argsort(np.sum(ker_X, axis=1))]

        L_Z_list = []
        base_Z = HZ.copy()
        cur_rank_z = self._gf2_rank(base_Z)
        for vec in ker_X:
            cand = np.vstack([base_Z, vec])
            new_rank = self._gf2_rank(cand)
            if new_rank > cur_rank_z:
                L_Z_list.append(vec)
                base_Z = cand
                cur_rank_z = new_rank
                if len(L_Z_list) == k:
                    break

        LX = np.array(L_X_list, dtype=np.uint8)
        LZ = np.array(L_Z_list, dtype=np.uint8)

        min_d = int(min(np.min(np.sum(LX, axis=1)), np.min(np.sum(LZ, axis=1))))
        for lvec in LX:
            w = int(np.sum(lvec))
            for srow in HX:
                w_cand = int(np.sum(lvec ^ srow))
                if w_cand < w:
                    w = w_cand
            if w < min_d:
                min_d = w

        return LX, LZ, min_d

    def _build_optimized_qldpc(self, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        rng = np.random.default_rng(12356)
        best_result = None
        best_dist = -1
        best_k = -1

        search_trials = 150 if L <= 48 else 60
        for _ in range(search_trials):
            sA = sorted([0] + [int(x) for x in rng.choice(range(1, L), 2, replace=False)])
            sB = sorted([0] + [int(x) for x in rng.choice(range(1, L), 2, replace=False)])
            A = self._circulant_matrix(L, sA)
            B = self._circulant_matrix(L, sB)
            HX = np.hstack([A, B])
            HZ = np.hstack([B.T, A.T])

            rx = self._gf2_rank(HX)
            rz = self._gf2_rank(HZ)
            k = (2 * L) - rx - rz
            if 4 <= k <= max(12, L // 4):
                LX, LZ, est_d = self._extract_logicals_and_distance(HX, HZ, k)
                if est_d > best_dist or (est_d == best_dist and k > best_k):
                    best_dist = est_d
                    best_k = k
                    best_result = (HX, HZ, LX, LZ, est_d)

        if best_result is None:
            raise RuntimeError(f"Failed to find valid QLDPC shifts for L={L}")
        return best_result

    @staticmethod
    def _rows_to_bitmasks(mat: np.ndarray) -> list[int]:
        masks = []
        for row in mat:
            m = 0
            for idx in np.flatnonzero(row):
                m |= 1 << int(idx)
            masks.append(m)
        return masks

    @staticmethod
    def _cols_to_bitmasks(mat: np.ndarray) -> list[int]:
        return QuantumCECC_BP_OSD._rows_to_bitmasks(mat.T)

    def _build_lookup_table(self, col_masks: list[int], max_weight: int = 2) -> dict[int, int]:
        table: dict[int, int] = {0: 0}
        n = len(col_masks)
        for c1 in range(n):
            s1 = col_masks[c1]
            if s1 not in table:
                table[s1] = 1 << c1
        if max_weight >= 2:
            for c1 in range(n):
                s1 = col_masks[c1]
                m1 = 1 << c1
                for c2 in range(c1 + 1, n):
                    s12 = s1 ^ col_masks[c2]
                    if s12 not in table:
                        table[s12] = m1 | (1 << c2)
        return table

    @staticmethod
    def _build_tanner_graph(H: np.ndarray) -> dict:
        """ベクトル化 Min-Sum BP 用のエッジインデックス配列を事前構築"""
        check_idx, var_idx = np.nonzero(H)
        n_checks, n_vars = H.shape
        n_edges = len(check_idx)

        # 各チェックノード・変数ノードに属するエッジ番号リスト
        check_edges = [np.flatnonzero(check_idx == c) for c in range(n_checks)]
        var_edges = [np.flatnonzero(var_idx == v) for v in range(n_vars)]

        # 均一次数（正則QLDPC: 行重み6, 列重み6）の場合は2次元配列化して超高速化
        check_deg = len(check_edges[0])
        var_deg = len(var_edges[0])
        is_regular = all(len(ce) == check_deg for ce in check_edges) and all(len(ve) == var_deg for ve in var_edges)

        return {
            "H": H,
            "n_checks": n_checks,
            "n_vars": n_vars,
            "n_edges": n_edges,
            "check_idx": check_idx,
            "var_idx": var_idx,
            "check_edges": np.array(check_edges, dtype=np.int32) if is_regular else check_edges,
            "var_edges": np.array(var_edges, dtype=np.int32) if is_regular else var_edges,
            "is_regular": is_regular,
        }

    def _compute_syndrome(self, err_mask: int, col_masks: list[int]) -> int:
        syn = 0
        tmp = err_mask
        while tmp:
            lsb = tmp & -tmp
            syn ^= col_masks[lsb.bit_length() - 1]
            tmp ^= lsb
        return syn

    def _run_min_sum_bp(self, syn_int: int, tanner: dict, p_prior: float = 0.015) -> tuple[bool, int, np.ndarray]:
        """
        【Normalized Min-Sum Belief Propagation (確率伝搬法)】
        シンドローム制約を満たす最小重みエラーを高速探索し、収束しない場合は
        事後対数尤度比 (Posterior LLR) を OSD-0 へ引き渡す。
        """
        n_checks = tanner["n_checks"]
        n_vars = tanner["n_vars"]
        n_edges = tanner["n_edges"]
        check_idx = tanner["check_idx"]
        var_idx = tanner["var_idx"]

        syn_vec = np.array([(syn_int >> i) & 1 for i in range(n_checks)], dtype=np.int8)
        syn_sign = 1.0 - 2.0 * syn_vec  # 0 -> +1.0, 1 -> -1.0

        # 事前 LLR: log((1 - p) / p) > 0（0である確信度）
        llr_0 = float(np.log((1.0 - p_prior) / max(p_prior, 1e-6)))
        v2c = np.full(n_edges, llr_0, dtype=np.float64)
        c2v = np.zeros(n_edges, dtype=np.float64)

        ce_mat = tanner["check_edges"]
        ve_mat = tanner["var_edges"]
        alpha = self.bp_alpha

        for _ in range(self.bp_max_iter):
            # 1. Check-to-Variable (C2V) 更新（ベクトル化 Min-Sum）
            v2c_ce = v2c[ce_mat]  # shape: (n_checks, deg)
            signs = np.where(v2c_ce < 0, -1.0, 1.0)
            abs_vals = np.abs(v2c_ce)

            total_sign = np.prod(signs, axis=1, keepdims=True) * syn_sign[:, None]
            excl_sign = total_sign * signs

            # 各行の最小値と2番目の最小値を高速取得
            part_idx = np.argpartition(abs_vals, 1, axis=1)
            min1_idx = part_idx[:, 0]
            min1_val = abs_vals[np.arange(n_checks), min1_idx]
            min2_val = abs_vals[np.arange(n_checks), part_idx[:, 1]]

            excl_min = np.broadcast_to(min1_val[:, None], abs_vals.shape).copy()
            excl_min[np.arange(n_checks), min1_idx] = min2_val

            c2v[ce_mat] = alpha * excl_sign * excl_min

            # 2. Variable-to-Check (V2C) & 事後 LLR 更新
            c2v_ve = c2v[ve_mat]  # shape: (n_vars, deg)
            post_llr = llr_0 + np.sum(c2v_ve, axis=1)

            # 硬判定（post_llr < 0 ならエラー=1と推定）
            hard_est = (post_llr < 0.0).astype(np.uint8)
            est_syn = (tanner["H"] @ hard_est) % 2
            if np.array_equal(est_syn, syn_vec):
                err_mask = 0
                for idx in np.flatnonzero(hard_est):
                    err_mask |= 1 << int(idx)
                return True, err_mask, post_llr

            v2c[ve_mat] = post_llr[:, None] - c2v_ve

        return False, 0, post_llr

    def _run_osd_0(self, syn_int: int, post_llr: np.ndarray, col_masks: list[int]) -> int:
        """
        【OSD-0 (Ordered Statistics Decoding Order-0)】
        BPが振動して収束しなかった場合、事後LLRが低い（＝エラー確率が高い）順に
        列をソートして1回だけ GF(2) ガウス消去法を実行し、最小重み解を確定させる。
        """
        order = np.argsort(post_llr)
        nrows = self.L
        ncols = self.n_qubits

        rows = [0] * nrows
        for j in range(ncols):
            cm = col_masks[int(order[j])]
            bit_j = 1 << j
            while cm:
                lsb = cm & -cm
                rows[lsb.bit_length() - 1] |= bit_j
                cm ^= lsb

        syn_bit = 1 << ncols
        s_tmp = syn_int
        while s_tmp:
            lsb = s_tmp & -s_tmp
            rows[lsb.bit_length() - 1] |= syn_bit
            s_tmp ^= lsb

        pivots = []
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            bit_c = 1 << c
            p = -1
            for i in range(r, nrows):
                if rows[i] & bit_c:
                    p = i
                    break
            if p == -1:
                continue
            if p != r:
                rows[r], rows[p] = rows[p], rows[r]
            pivots.append(c)
            piv_row = rows[r]
            for i in range(nrows):
                if i != r and (rows[i] & bit_c):
                    rows[i] ^= piv_row
            r += 1

        err_mask = 0
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                err_mask |= 1 << int(order[pc])
        return err_mask

    def decode_pauli_sector(self, syn_int: int, table: dict[int, int], tanner: dict, col_masks: list[int], p_prior: float = 0.015) -> int:
        # 1. 第1・2層: O(1) 辞書 (Weight-1 / Weight-2)
        if syn_int in table:
            return table[syn_int]

        # 2. Meet-in-the-Middle 中間一致探索 (Weight-3)
        for c1 in range(self.n_qubits):
            m2 = table.get(syn_int ^ col_masks[c1])
            if m2 is not None and ((1 << c1) & m2) == 0:
                return (1 << c1) | m2

        # 3. 第3層: Min-Sum BP + OSD-0 (Weight-4〜10+ 多重エラー)
        converged, bp_mask, post_llr = self._run_min_sum_bp(syn_int, tanner, p_prior=p_prior)
        if converged:
            return bp_mask
        return self._run_osd_0(syn_int, post_llr, col_masks)

    @staticmethod
    def is_logical_error_free(residual_mask: int, logical_op_masks: list[int]) -> bool:
        for lop in logical_op_masks:
            if (residual_mask & lop).bit_count() % 2 != 0:
                return False
        return True

    def simulate_quantum_cycle(self, err_x_mask: int, err_z_mask: int, p_prior: float = 0.015) -> tuple[bool, bool]:
        syn_X = self._compute_syndrome(err_x_mask, self.H_Z_col_masks)
        syn_Z = self._compute_syndrome(err_z_mask, self.H_X_col_masks)

        est_X = self.decode_pauli_sector(syn_X, self.table_X, self.tanner_X, self.H_Z_col_masks, p_prior=p_prior)
        est_Z = self.decode_pauli_sector(syn_Z, self.table_Z, self.tanner_Z, self.H_X_col_masks, p_prior=p_prior)

        ok_X = self.is_logical_error_free(err_x_mask ^ est_X, self.L_Z_row_masks)
        ok_Z = self.is_logical_error_free(err_z_mask ^ est_Z, self.L_X_row_masks)
        return ok_X, ok_Z


# ==============================================================================
# BP + OSD 性能検証ベンチマーク (L = 24 および L = 168)
# ==============================================================================
if __name__ == "__main__":
    for lift_L in [24, 168]:
        t0 = time.perf_counter()
        qcecc = QuantumCECC_BP_OSD(lift_size=lift_L, bp_max_iter=30, bp_alpha=0.8)
        dt_init = time.perf_counter() - t0

        print("=" * 82)
        print(f"【Quantum CECC BP+OSD (v3.0) 検証】 リフト周期 L = {lift_L}")
        print("=" * 82)
        print(f"  ・符号パラメータ [[n, k, d_est]]   : [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]]")
        print(f"  ・デコーダ構成                     : O(1)辞書 + Vectorized Min-Sum BP + LLR順 OSD-0")
        print(f"  ・初期化所要時間                   : {dt_init:.4f} 秒")

        rng = np.random.default_rng(2026)
        trials = 1000

        for p_phys in [0.005, 0.01, 0.02]:
            t_p = time.perf_counter()
            success_both = 0
            p_sector = max(0.003, (2.0 / 3.0) * p_phys)

            for _ in range(trials):
                err_x = 0
                err_z = 0
                for q in range(qcecc.n_qubits):
                    r = rng.random()
                    if r < p_phys / 3.0:
                        err_x |= 1 << q
                    elif r < 2.0 * p_phys / 3.0:
                        err_z |= 1 << q
                    elif r < p_phys:
                        err_x |= 1 << q
                        err_z |= 1 << q

                ok_x, ok_z = qcecc.simulate_quantum_cycle(err_x, err_z, p_prior=p_sector)
                if ok_x and ok_z:
                    success_both += 1

            dt_p = time.perf_counter() - t_p
            print(
                f"  -> 物理エラー率 p={p_phys*100:4.1f}% (X/Z/Y脱分極): "
                f"論理保持率 = {success_both}/{trials} ({success_both/trials*100:.2f}%) | 時間: {dt_p:.2f} 秒"
            )
        print()
