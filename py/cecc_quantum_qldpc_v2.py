import time
import numpy as np

class QuantumCECCEnhanced:
    """
    【Quantum CECC Enhanced (v2.0): 高距離シフト最適化 & ビット演算 ISD 統合版】
    - 符号距離 d の最大化探索: 論理演算子の最小重み（符号距離 d）が大きくなるクライン巡回シフトを自動選別
    - 3段階量子デコーダ:
        1. O(1) シンドローム辞書 (Weight-1 / Weight-2)
        2. Meet-in-the-Middle 中間一致探索 (Weight-3 / Weight-4)
        3. 完全ビット演算 GF(2) ISD ソルバー (Weight-5+ 多重エラー対応)
    """

    def __init__(self, lift_size: int = 24, isd_iters: int = 40):
        self.L = lift_size
        self.isd_iters = isd_iters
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

        # Xエラー用 / Zエラー用 O(1) ハッシュ辞書（Weight-1 & 2）
        self.table_X = self._build_lookup_table(self.H_Z_col_masks, max_weight=2)
        self.table_Z = self._build_lookup_table(self.H_X_col_masks, max_weight=2)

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
        """論理演算子 (L_X, L_Z) を抽出し、低重み簡約による符号距離 d の上界を評価する"""
        ker_Z = self._gf2_nullspace(HZ)
        # 重み順にソートして短い基底を優先（符号距離の評価精度を高める）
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

        # スタビライザーとのペアワイズ簡約で論理演算子の最小重み（符号距離 d）を推定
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
        """符号距離 d が最大化するクライン巡回シフト組 (sA, sB) を探索"""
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
        return QuantumCECCEnhanced._rows_to_bitmasks(mat.T)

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

    def _compute_syndrome(self, err_mask: int, col_masks: list[int]) -> int:
        syn = 0
        tmp = err_mask
        while tmp:
            lsb = tmp & -tmp
            syn ^= col_masks[lsb.bit_length() - 1]
            tmp ^= lsb
        return syn

    def _quantum_bitwise_isd(self, syn_int: int, col_masks: list[int]) -> int:
        """
        【第3層: 量子用 完全ビット演算 ISD (Weight-5+ 多重エラー対応)】
        辞書・Meet-in-the-Middle で捕捉できない5個以上の同時エラーに対し、
        H_X / H_Z の行ビットマスク上でランダム情報集合復号を実行し最小重み解を抽出する。
        """
        nrows = self.L
        ncols = self.n_qubits
        rng = np.random.default_rng(777)

        best_mask = 0
        best_w = ncols + 1
        syn_bit = 1 << ncols

        for _ in range(self.isd_iters):
            perm = rng.permutation(ncols)
            rows = [0] * nrows
            for j in range(ncols):
                cm = col_masks[int(perm[j])]
                bit_j = 1 << j
                while cm:
                    lsb = cm & -cm
                    rows[lsb.bit_length() - 1] |= bit_j
                    cm ^= lsb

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

            # ランク不足のスタビライザーでも無矛盾なら解を構成可能
            consistent = True
            for i in range(r, nrows):
                if rows[i] & syn_bit:
                    consistent = False
                    break

            if consistent:
                cand_mask = 0
                w_cand = 0
                for ri, pc in enumerate(pivots):
                    if rows[ri] & syn_bit:
                        cand_mask |= 1 << int(perm[pc])
                        w_cand += 1
                        if w_cand >= best_w:
                            break
                if w_cand < best_w:
                    best_w = w_cand
                    best_mask = cand_mask
                    if best_w <= 6:
                        return best_mask

        return best_mask

    def decode_pauli_sector(self, syn_int: int, table: dict[int, int], col_masks: list[int]) -> int:
        # 1. 第1・2層: O(1) 辞書 (Weight-1 / Weight-2)
        if syn_int in table:
            return table[syn_int]

        # 2. Meet-in-the-Middle 中間一致探索 (Weight-3 / Weight-4)
        for k1, m1 in table.items():
            if k1 == 0:
                continue
            m2 = table.get(syn_int ^ k1)
            if m2 is not None and (m1 & m2) == 0:
                return m1 | m2

        # 3. 第3層: 完全ビット演算 ISD (Weight-5+ 多重エラー)
        return self._quantum_bitwise_isd(syn_int, col_masks)

    @staticmethod
    def is_logical_error_free(residual_mask: int, logical_op_masks: list[int]) -> bool:
        for lop in logical_op_masks:
            if (residual_mask & lop).bit_count() % 2 != 0:
                return False
        return True

    def simulate_quantum_cycle(self, err_x_mask: int, err_z_mask: int) -> tuple[bool, bool]:
        syn_X = self._compute_syndrome(err_x_mask, self.H_Z_col_masks)
        syn_Z = self._compute_syndrome(err_z_mask, self.H_X_col_masks)

        est_X = self.decode_pauli_sector(syn_X, self.table_X, self.H_Z_col_masks)
        est_Z = self.decode_pauli_sector(syn_Z, self.table_Z, self.H_X_col_masks)

        ok_X = self.is_logical_error_free(err_x_mask ^ est_X, self.L_Z_row_masks)
        ok_Z = self.is_logical_error_free(err_z_mask ^ est_Z, self.L_X_row_masks)
        return ok_X, ok_Z


# ==============================================================================
# 強化版ベンチマーク（符号距離 d 最適化 + Weight-5+ ISD 統合）
# ==============================================================================
if __name__ == "__main__":
    for lift_L in [24, 168]:
        t0 = time.perf_counter()
        qcecc = QuantumCECCEnhanced(lift_size=lift_L, isd_iters=45)
        dt_init = time.perf_counter() - t0

        row_w = int(np.max(np.sum(qcecc.H_X, axis=1)))
        print("=" * 80)
        print(f"【Quantum CECC Enhanced (v2.0) 検証】 リフト周期 L = {lift_L}")
        print("=" * 80)
        print(f"  ・符号パラメータ [[n, k, d_est]]   : [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]]")
        print(f"  ・スタビライザー最大行重み (疎密度): {row_w} (CNOTゲート数 {row_w} 回)")
        print(f"  ・符号距離最適化＆初期化時間       : {dt_init:.4f} 秒")

        rng = np.random.default_rng(2026)
        trials = 1000

        for p_phys in [0.005, 0.01, 0.02]:
            t_p = time.perf_counter()
            success_both = 0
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

                ok_x, ok_z = qcecc.simulate_quantum_cycle(err_x, err_z)
                if ok_x and ok_z:
                    success_both += 1

            dt_p = time.perf_counter() - t_p
            print(
                f"  -> 物理エラー率 p={p_phys*100:4.1f}% (X/Z/Y脱分極): "
                f"論理保持率 = {success_both}/{trials} ({success_both/trials*100:.2f}%) | 時間: {dt_p:.2f} 秒"
            )
        print()
