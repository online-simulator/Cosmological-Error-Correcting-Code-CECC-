import time
import numpy as np


class ClassicalHybridCECCFast:
    """
    【CECC Classical Ultra-Fast (v3.2): Meet-in-the-Middle & Bitwise ISD 搭載版】
    - 第1層 (L1_PASSIVE): パディング領域のゼロ判定（演算ゼロ遮断）
    - 第2層 (L2_LOOKUP): 事前構築ハッシュ辞書による Weight-1 / Weight-2 の O(1) 復元
    - 第3層 (L3_OSD): Meet-in-the-Middle による Weight-3/4 高速特定 + 完全ビット演算 ISD (Weight-5+)
    """

    def __init__(self, spinor_matrix_size: int = 64, max_lookup_weight: int = 2):
        if spinor_matrix_size < 1:
            raise ValueError("spinor_matrix_size must be >= 1")

        self.d_boson = 24
        self.sym_klein = 168
        self.spinor_matrix_size = spinor_matrix_size
        self.ch_total = self.d_boson * self.spinor_matrix_size

        self.rank_target = self.ch_total // 6
        self.logical_dim = self.rank_target // 4
        self.padding_dim = self.rank_target - self.logical_dim
        self.ratio_ad = (np.pi / 6.0) / (1.0 / np.sqrt(2.0))

        self.H_X, self.H_Z = self._generate_matrices()
        self.G_decode = self._compute_gf2_left_inverse(self.H_X)

        self.H_X_row_masks = self._rows_to_bitmasks(self.H_X)
        self.G_decode_row_masks = self._rows_to_bitmasks(self.G_decode)
        self.H_Z_col_masks = self._cols_to_bitmasks(self.H_Z)

        self.logical_mask = (1 << self.logical_dim) - 1
        self.padding_mask = ((1 << self.rank_target) - 1) ^ self.logical_mask

        self.syndrome_table = self._build_syndrome_lookup_table(max_weight=max_lookup_weight)
        # Meet-in-the-Middle 高速探索用のキーリスト（Weight-2 エントリ中心）
        self.mitm_keys = [k for k, v in self.syndrome_table.items() if len(v) == 2]

        self.H_Z_right_inv = self._compute_gf2_left_inverse(self.H_Z)
        self.H_Z_right_inv_col_masks = self._cols_to_bitmasks(self.H_Z_right_inv)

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
        return ClassicalHybridCECCFast._rows_to_bitmasks(mat.T)

    def _generate_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(12356)
        zeta_zeros = np.sort(rng.uniform(14.1347, 500.0, self.rank_target))
        H_X = np.zeros((self.rank_target, self.ch_total), dtype=np.uint8)

        full_blocks = self.ch_total // self.sym_klein
        remainder = self.ch_total % self.sym_klein
        arange_klein = np.arange(self.sym_klein)

        for k in range(self.rank_target):
            gamma = zeta_zeros[k]
            base_pattern = np.sin(gamma * arange_klein / self.sym_klein * np.pi * self.ratio_ad)
            base_binary = (base_pattern > np.median(base_pattern)).astype(np.uint8)

            for block in range(full_blocks):
                shift = (k * block) % self.sym_klein
                start = block * self.sym_klein
                H_X[k, start : start + self.sym_klein] = np.roll(base_binary, shift)

            if remainder > 0:
                shift = (k * full_blocks) % self.sym_klein
                rolled = np.roll(base_binary, shift)
                H_X[k, full_blocks * self.sym_klein :] = rolled[:remainder]

        H_Z = self._compute_gf2_nullspace_basis(H_X, self.rank_target)
        return H_X, H_Z

    @staticmethod
    def _compute_gf2_nullspace_basis(H_X: np.ndarray, num_rows_needed: int) -> np.ndarray:
        A = H_X.copy()
        nrows, ncols = A.shape
        pivots = []
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            pivot_rows = np.flatnonzero(A[r:, c])
            if len(pivot_rows) == 0:
                continue
            p = int(pivot_rows[0]) + r
            if p != r:
                A[[r, p]] = A[[p, r]]
            pivots.append(c)
            target_rows = np.flatnonzero(A[:, c])
            target_rows = target_rows[target_rows != r]
            A[target_rows] ^= A[r]
            r += 1

        pivot_set = set(pivots)
        free_cols = [c for c in range(ncols) if c not in pivot_set]

        basis = np.zeros((num_rows_needed, ncols), dtype=np.uint8)
        for idx in range(min(num_rows_needed, len(free_cols))):
            f_col = free_cols[idx]
            basis[idx, f_col] = 1
            for ri, p_col in enumerate(pivots):
                basis[idx, p_col] = A[ri, f_col]
        return basis

    @staticmethod
    def _compute_gf2_left_inverse(H: np.ndarray) -> np.ndarray:
        nrows, ncols = H.shape
        augmented = np.hstack([H.T.copy(), np.eye(ncols, dtype=np.uint8)])
        r = 0
        for c in range(nrows):
            if r >= ncols:
                break
            pivot_rows = np.flatnonzero(augmented[r:, c])
            if len(pivot_rows) == 0:
                continue
            p = int(pivot_rows[0]) + r
            if p != r:
                augmented[[r, p]] = augmented[[p, r]]
            target_rows = np.flatnonzero(augmented[:, c])
            target_rows = target_rows[target_rows != r]
            augmented[target_rows] ^= augmented[r]
            r += 1
        return augmented[:nrows, nrows:].T

    def _build_syndrome_lookup_table(self, max_weight: int = 2) -> dict[int, tuple[int, ...]]:
        G_logic = self.G_decode[:, : self.logical_dim]
        active_cols = [int(c) for c in np.flatnonzero(np.any(G_logic == 1, axis=1))]
        active_set = set(active_cols)
        sink_cols = [c for c in range(self.ch_total) if c not in active_set]

        lookup: dict[int, tuple[int, ...]] = {}

        for col in range(self.ch_total):
            syn = self.H_Z_col_masks[col]
            if syn not in lookup:
                lookup[syn] = (col,)

        if max_weight >= 2:
            n_act = len(active_cols)
            for i in range(n_act):
                c1 = active_cols[i]
                s1 = self.H_Z_col_masks[c1]
                for j in range(i + 1, n_act):
                    c2 = active_cols[j]
                    syn12 = s1 ^ self.H_Z_col_masks[c2]
                    if syn12 not in lookup:
                        lookup[syn12] = (c1, c2)

            for c1 in active_cols:
                s1 = self.H_Z_col_masks[c1]
                for c2 in sink_cols:
                    syn12 = s1 ^ self.H_Z_col_masks[c2]
                    if syn12 not in lookup:
                        lookup[syn12] = (c1, c2)

        self.active_cols = active_cols
        return lookup

    def encode_int(self, logical_int: int) -> int:
        codeword = 0
        temp = logical_int & self.logical_mask
        while temp:
            lsb = temp & -temp
            codeword ^= self.H_X_row_masks[lsb.bit_length() - 1]
            temp ^= lsb
        return codeword

    def _project_g_decode(self, block_int: int) -> int:
        res = 0
        temp = block_int
        while temp:
            lsb = temp & -temp
            res ^= self.G_decode_row_masks[lsb.bit_length() - 1]
            temp ^= lsb
        return res

    def _compute_syndrome(self, block_int: int) -> int:
        syn = 0
        temp = block_int
        while temp:
            lsb = temp & -temp
            syn ^= self.H_Z_col_masks[lsb.bit_length() - 1]
            temp ^= lsb
        return syn

    def _bitwise_isd_step(self, syn_int: int, num_iters: int = 35) -> int:
        """
        【完全ビット演算 ISD (情報集合復号)】
        NumPy配列生成を排除し、256本のPython整数行マスクに対するビットシフトとXORのみで
        GF(2) ガウス・ジョルダン消去法を実行する。
        """
        # 初期解（右逆行列による標準解）
        best_mask = 0
        temp = syn_int
        while temp:
            lsb = temp & -temp
            best_mask ^= self.H_Z_right_inv_col_masks[lsb.bit_length() - 1]
            temp ^= lsb
        best_w = best_mask.bit_count()
        if best_w <= 5:
            return best_mask

        nrows = self.rank_target
        ncols = self.ch_total
        rng = np.random.default_rng(42)
        col_masks = self.H_Z_col_masks

        for _ in range(num_iters):
            perm = rng.permutation(ncols)
            # 行ごとのビットマスクを構築（第 ncols ビットにシンドロームを格納）
            rows = [0] * nrows
            for j in range(ncols):
                cm = col_masks[int(perm[j])]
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

            # ビット並列ガウス・ジョルダン消去法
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

            if len(pivots) == nrows:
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
                    if best_w <= 5:
                        return best_mask

        return best_mask

    def _solve_dynamic_osd(self, syn_int: int) -> int:
        """
        【第3層: Meet-in-the-Middle + 完全ビット演算 ISD ソルバー】
        """
        table = self.syndrome_table
        col_masks = self.H_Z_col_masks

        # --- Step 1: Weight-3 完全捕捉 (active_col 1本 + 辞書 2本) ---
        for c1 in self.active_cols:
            pair = table.get(syn_int ^ col_masks[c1])
            if pair is not None and c1 not in pair:
                err_mask = 1 << c1
                for pos in pair:
                    err_mask |= 1 << pos
                if err_mask.bit_count() <= 3:
                    return err_mask

        # --- Step 2: Weight-4 Meet-in-the-Middle 高速捕捉 (辞書ペア + 辞書ペア) ---
        for k1 in self.mitm_keys:
            pair2 = table.get(syn_int ^ k1)
            if pair2 is not None:
                pair1 = table[k1]
                err_mask = 0
                for pos in pair1:
                    err_mask |= 1 << pos
                for pos in pair2:
                    err_mask |= 1 << pos
                if err_mask.bit_count() == len(pair1) + len(pair2):
                    return err_mask

        # --- Step 3: Weight-5+ 用 完全ビット演算 ISD ---
        return self._bitwise_isd_step(syn_int, num_iters=35)

    def decode_int(self, noisy_int: int) -> tuple[int, str]:
        recovered_full = self._project_g_decode(noisy_int)
        if (recovered_full & self.padding_mask) == 0:
            return recovered_full & self.logical_mask, "L1_PASSIVE"

        syn_int = self._compute_syndrome(noisy_int)
        pair = self.syndrome_table.get(syn_int)
        if pair is not None:
            corrected_int = noisy_int
            for pos in pair:
                corrected_int ^= 1 << pos
            rec = self._project_g_decode(corrected_int)
            return rec & self.logical_mask, "L2_LOOKUP_W12"

        err_mask = self._solve_dynamic_osd(syn_int)
        corrected_int = noisy_int ^ err_mask
        rec = self._project_g_decode(corrected_int)
        return rec & self.logical_mask, "L3_OSD_W3_PLUS"


# ==============================================================================
# 高速化ベンチマーク実行
# ==============================================================================
if __name__ == "__main__":
    t0 = time.perf_counter()
    cecc = ClassicalHybridCECCFast(spinor_matrix_size=64, max_lookup_weight=2)
    t_init = time.perf_counter() - t0
    print(f"[初期化完了] 所要時間: {t_init:.4f} 秒 | 辞書サイズ: {len(cecc.syndrome_table):,} 件")

    rng = np.random.default_rng(777)
    logic_int = int(rng.integers(0, 1 << 63))
    cw_int = cecc.encode_int(logic_int)

    for weight in [1, 2, 3, 4, 5]:
        trials = 1000
        counts = {"L1_PASSIVE": 0, "L2_LOOKUP_W12": 0, "L3_OSD_W3_PLUS": 0}
        ok = 0
        t_start = time.perf_counter()

        for seed in range(trials):
            r_err = np.random.default_rng(seed + weight * 10000)
            err_positions = r_err.choice(cecc.ch_total, weight, replace=False)
            noisy_int = cw_int
            for pos in err_positions:
                noisy_int ^= 1 << int(pos)

            rec_int, mode = cecc.decode_int(noisy_int)
            counts[mode] += 1
            if rec_int == logic_int:
                ok += 1

        elapsed = time.perf_counter() - t_start
        print(
            f"Weight-{weight}: 復元率 {ok}/{trials} ({ok/trials*100:.1f}%) | "
            f"L1:{counts['L1_PASSIVE']} L2:{counts['L2_LOOKUP_W12']} L3:{counts['L3_OSD_W3_PLUS']} | "
            f"時間: {elapsed:.4f} 秒"
        )
