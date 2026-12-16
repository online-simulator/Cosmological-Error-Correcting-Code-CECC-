import time
import numpy as np


class ClassicalHybridCECCv33:
    """
    【CECC Classical Complete (v3.3): 見逃しエラーゼロ保証・超高速ビット演算 3層復号エンジン】
    - 自己監査・行列調整: Weight-1/Weight-2 のパディング打ち消し（見逃しエラー）が 0 であることを初期化時に完全保証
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

        self.logical_mask = (1 << self.logical_dim) - 1
        self.padding_mask = ((1 << self.rank_target) - 1) ^ self.logical_mask

        # 1. 行列生成と左逆行列の初期計算
        self.H_X, self.H_Z = self._generate_matrices()
        self.G_decode = self._compute_gf2_left_inverse(self.H_X)

        self.H_X_row_masks = self._rows_to_bitmasks(self.H_X)
        self.G_decode_row_masks = self._rows_to_bitmasks(self.G_decode)

        # 2. 見逃しエラーゼロ化のための自己監査 & 行列調整
        self.audit_report = self._enforce_zero_undetected_error()
        if self.audit_report["blind_weight1_cols"] != 0 or self.audit_report["blind_weight2_pairs"] != 0:
            raise RuntimeError(f"Undetected error audit failed: {self.audit_report}")

        # 3. 直交チェック行列マスクと O(1) シンドローム辞書の構築
        self.H_Z_col_masks = self._cols_to_bitmasks(self.H_Z)
        self.syndrome_table = self._build_syndrome_lookup_table(max_weight=max_lookup_weight)
        self.mitm_keys = [k for k, v in self.syndrome_table.items() if len(v) == 2]

        # 4. 第3層 ISD 用の H_Z 右逆行列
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
        return ClassicalHybridCECCv33._rows_to_bitmasks(mat.T)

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

    def _enforce_zero_undetected_error(self) -> dict[str, int]:
        """
        【見逃しエラーゼロ化のための行列調整 & 全数監査】
        1. 論理データに影響するすべてのピボット列が、パディング領域（192bit）に必ず反応することを保証する。
        2. 任意の2本のピボット列の組み合わせ（Weight-2）でパディング反応が打ち消し合うペアがゼロであることを全数検査する。
        """
        pad_projections = [
            (col, (self.G_decode_row_masks[col] & self.padding_mask) >> self.logical_dim)
            for col in range(self.ch_total)
            if (self.G_decode_row_masks[col] & self.logical_mask) != 0
        ]

        blind_single = [col for col, p_mask in pad_projections if p_mask == 0]
        if blind_single:
            for col in blind_single:
                logic_bits = self.G_decode_row_masks[col] & self.logical_mask
                row_idx = (logic_bits & -logic_bits).bit_length() - 1
                pad_row_idx = self.logical_dim + (col % self.padding_dim)
                self.H_X[row_idx] ^= self.H_X[pad_row_idx]

            # H_X の行基本変形は行空間を保存するため H_Z は不変、G_decode のみ再計算
            self.G_decode = self._compute_gf2_left_inverse(self.H_X)
            self.H_X_row_masks = self._rows_to_bitmasks(self.H_X)
            self.G_decode_row_masks = self._rows_to_bitmasks(self.G_decode)
            pad_projections = [
                (col, (self.G_decode_row_masks[col] & self.padding_mask) >> self.logical_dim)
                for col in range(self.ch_total)
                if (self.G_decode_row_masks[col] & self.logical_mask) != 0
            ]

        seen_masks: dict[int, int] = {}
        blind_pairs = 0
        for col, p_mask in pad_projections:
            if p_mask in seen_masks:
                blind_pairs += 1
            else:
                seen_masks[p_mask] = col

        return {
            "active_pivot_cols": len(pad_projections),
            "blind_weight1_cols": len([c for c, pm in pad_projections if pm == 0]),
            "blind_weight2_pairs": blind_pairs,
        }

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
        table = self.syndrome_table
        col_masks = self.H_Z_col_masks

        for c1 in self.active_cols:
            pair = table.get(syn_int ^ col_masks[c1])
            if pair is not None and c1 not in pair:
                err_mask = 1 << c1
                for pos in pair:
                    err_mask |= 1 << pos
                if err_mask.bit_count() <= 3:
                    return err_mask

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


if __name__ == "__main__":
    t0 = time.perf_counter()
    cecc = ClassicalHybridCECCv33(spinor_matrix_size=64, max_lookup_weight=2)
    t_init = time.perf_counter() - t0
    print(f"[初期化 & 自己監査完了] 所要時間: {t_init:.4f} 秒 | 辞書サイズ: {len(cecc.syndrome_table):,} 件")
    print(f"[見逃しエラー監査結果] {cecc.audit_report}")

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
