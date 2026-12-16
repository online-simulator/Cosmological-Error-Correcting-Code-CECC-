import time
import numpy as np


class ClassicalHybridCECC:
    """
    【CECC Classical Optimized (v3.1): 高速ビット演算・3層階層型誤り訂正エンジン】
    - 第1層 (L1_PASSIVE): パディング領域のゼロ判定による O(1) 早期リターン（約83.3%を演算ゼロで遮断）
    - 第2層 (L2_LOOKUP): 事前構築ハッシュ辞書による Weight-1 / Weight-2 の O(1) 即時復元
    - 第3層 (L3_OSD): 辞書ミス時（Weight-3〜5+）の重複排除型・動的 GF(2) OSD/ISD ソルバー
    """

    def __init__(self, spinor_matrix_size: int = 64, max_lookup_weight: int = 2):
        if spinor_matrix_size < 1:
            raise ValueError("spinor_matrix_size must be >= 1")

        self.d_boson = 24
        self.sym_klein = 168
        self.spinor_matrix_size = spinor_matrix_size
        self.ch_total = self.d_boson * self.spinor_matrix_size  # 1536 ch (N=64)

        # 1:5 チャネル分配 (256 : 1280)
        self.rank_target = self.ch_total // 6                   # 256 bits
        self.logical_dim = self.rank_target // 4                # 64 bits
        self.padding_dim = self.rank_target - self.logical_dim  # 192 bits
        self.ratio_ad = (np.pi / 6.0) / (1.0 / np.sqrt(2.0))

        # 1. スタビライザー行列の生成（全チャネル充填対応）
        self.H_X, self.H_Z = self._generate_matrices()

        # 2. 第1層パッシブ復号窓（左逆行列）の計算
        self.G_decode = self._compute_gf2_left_inverse(self.H_X)

        # ビット演算高速化用の列マスク事前計算（Python任意長整数）
        self.H_X_row_masks = self._rows_to_bitmasks(self.H_X)
        self.G_decode_row_masks = self._rows_to_bitmasks(self.G_decode)
        self.H_Z_col_masks = self._cols_to_bitmasks(self.H_Z)

        # 論理データ（下位 logical_dim ビット）とパディング（上位 padding_dim ビット）のマスク
        self.logical_mask = (1 << self.logical_dim) - 1
        self.padding_mask = ((1 << self.rank_target) - 1) ^ self.logical_mask

        # 3. 第2層 O(1) シンドローム辞書の構築
        self.syndrome_table = self._build_syndrome_lookup_table(max_weight=max_lookup_weight)

        # 4. 第3層 ISD 用の H_Z 右逆行列
        self.H_Z_right_inv = self._compute_gf2_left_inverse(self.H_Z)

    @staticmethod
    def _rows_to_bitmasks(mat: np.ndarray) -> list[int]:
        """2次元バイナリ配列の各行をPython整数ビットマスクに変換"""
        masks = []
        for row in mat:
            m = 0
            for idx in np.flatnonzero(row):
                m |= 1 << int(idx)
            masks.append(m)
        return masks

    @staticmethod
    def _cols_to_bitmasks(mat: np.ndarray) -> list[int]:
        """2次元バイナリ配列の各列をPython整数ビットマスクに変換"""
        return ClassicalHybridCECC._rows_to_bitmasks(mat.T)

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

            # 完全周期ブロックのタイリング
            for block in range(full_blocks):
                shift = (k * block) % self.sym_klein
                start = block * self.sym_klein
                H_X[k, start : start + self.sym_klein] = np.roll(base_binary, shift)

            # 端数チャネル（N=64時の残り24ch等）もゼロ放置せず巡回充填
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
            # ベクトル化XOR掃き出し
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
        """整数ビットマスクをキーにした超高速 O(1) シンドローム辞書"""
        G_logic = self.G_decode[:, : self.logical_dim]
        active_cols = [int(c) for c in np.flatnonzero(np.any(G_logic == 1, axis=1))]
        active_set = set(active_cols)
        sink_cols = [c for c in range(self.ch_total) if c not in active_set]

        lookup: dict[int, tuple[int, ...]] = {}

        # Weight-1: 全列
        for col in range(self.ch_total):
            syn = self.H_Z_col_masks[col]
            if syn not in lookup:
                lookup[syn] = (col,)

        if max_weight >= 2:
            # Weight-2 (1): アクティブ列同士のペア
            n_act = len(active_cols)
            for i in range(n_act):
                c1 = active_cols[i]
                s1 = self.H_Z_col_masks[c1]
                for j in range(i + 1, n_act):
                    c2 = active_cols[j]
                    syn12 = s1 ^ self.H_Z_col_masks[c2]
                    if syn12 not in lookup:
                        lookup[syn12] = (c1, c2)

            # Weight-2 (2): アクティブ列 × シンク列の混合ペア
            for c1 in active_cols:
                s1 = self.H_Z_col_masks[c1]
                for c2 in sink_cols:
                    syn12 = s1 ^ self.H_Z_col_masks[c2]
                    if syn12 not in lookup:
                        lookup[syn12] = (c1, c2)

        self.active_cols = active_cols
        return lookup

    def encode_int(self, logical_int: int) -> int:
        """64bit整数データを 1536bit 符号語整数へ高速エンコード"""
        codeword = 0
        temp = logical_int & self.logical_mask
        while temp:
            lsb = temp & -temp
            row_idx = lsb.bit_length() - 1
            codeword ^= self.H_X_row_masks[row_idx]
            temp ^= lsb
        return codeword

    def encode(self, logical_data: np.ndarray) -> np.ndarray:
        """NumPy配列インターフェース互換用エンコーダ"""
        logical_int = 0
        for idx in np.flatnonzero(logical_data):
            logical_int |= 1 << int(idx)
        cw_int = self.encode_int(logical_int)
        out = np.zeros(self.ch_total, dtype=np.uint8)
        for c in range(self.ch_total):
            if (cw_int >> c) & 1:
                out[c] = 1
        return out

    def _project_g_decode(self, block_int: int) -> int:
        """受信1536bit整数に G_decode を高速乗算し 256bit 整数を返す"""
        res = 0
        temp = block_int
        while temp:
            lsb = temp & -temp
            col_idx = lsb.bit_length() - 1
            res ^= self.G_decode_row_masks[col_idx]
            temp ^= lsb
        return res

    def _compute_syndrome(self, block_int: int) -> int:
        """受信1536bit整数から 256bit シンドローム整数を高速計算"""
        syn = 0
        temp = block_int
        while temp:
            lsb = temp & -temp
            col_idx = lsb.bit_length() - 1
            syn ^= self.H_Z_col_masks[col_idx]
            temp ^= lsb
        return syn

    def _solve_dynamic_osd(self, syn_int: int) -> int:
        """
        【第3層: 重複排除型 動的 OSD + ISD ソルバー】
        エッジケース（列インデックス重複による重み打ち消し）を厳密に排除して探索する。
        """
        # --- Step 1: Weight-3 完全捕捉 ---
        for c1 in self.active_cols:
            rem1 = syn_int ^ self.H_Z_col_masks[c1]
            pair = self.syndrome_table.get(rem1)
            if pair is not None and c1 not in pair:
                err_mask = 1 << c1
                for pos in pair:
                    err_mask |= 1 << pos
                if err_mask.bit_count() <= 3:
                    return err_mask

        # --- Step 2: Weight-4 捕捉 ---
        n_act = len(self.active_cols)
        for i in range(n_act):
            c1 = self.active_cols[i]
            s1 = syn_int ^ self.H_Z_col_masks[c1]
            for j in range(i + 1, n_act):
                c2 = self.active_cols[j]
                rem2 = s1 ^ self.H_Z_col_masks[c2]
                pair = self.syndrome_table.get(rem2)
                if pair is not None and c1 not in pair and c2 not in pair:
                    err_mask = (1 << c1) | (1 << c2)
                    for pos in pair:
                        err_mask |= 1 << pos
                    if err_mask.bit_count() <= 4:
                        return err_mask

        # --- Step 3: Weight-5+ 用 情報集合復号 (ISD) ---
        syn_arr = np.array(
            [(syn_int >> i) & 1 for i in range(self.rank_target)],
            dtype=np.uint8,
        )
        best_e_arr = np.dot(syn_arr, self.H_Z_right_inv.T) % 2
        best_w = int(np.sum(best_e_arr))
        best_mask = 0
        for idx in np.flatnonzero(best_e_arr):
            best_mask |= 1 << int(idx)

        rng = np.random.default_rng(42)
        nrows, ncols_p = self.H_Z.shape
        for _ in range(40):
            perm = rng.permutation(ncols_p)
            aug = np.hstack([self.H_Z[:, perm], syn_arr[:, None]])
            pivots = []
            r = 0
            for c in range(ncols_p):
                if r >= nrows:
                    break
                p_rows = np.flatnonzero(aug[r:, c])
                if len(p_rows) == 0:
                    continue
                p = int(p_rows[0]) + r
                if p != r:
                    aug[[r, p]] = aug[[p, r]]
                pivots.append(c)
                target_rows = np.flatnonzero(aug[:, c])
                target_rows = target_rows[target_rows != r]
                aug[target_rows] ^= aug[r]
                r += 1

            if len(pivots) == nrows:
                e_perm = np.zeros(ncols_p, dtype=np.uint8)
                for ri, pc in enumerate(pivots):
                    e_perm[pc] = aug[ri, -1]
                w_cand = int(np.sum(e_perm))
                if w_cand < best_w:
                    best_w = w_cand
                    best_mask = 0
                    for idx in np.flatnonzero(e_perm):
                        best_mask |= 1 << int(perm[idx])
                    if best_w <= 5:
                        return best_mask

        return best_mask

    def decode_int(self, noisy_int: int) -> tuple[int, str]:
        """ビットマスク直接入力による超高速3層復号"""
        # 第1層: パッシブ防壁（パディング領域チェック）
        recovered_full = self._project_g_decode(noisy_int)
        if (recovered_full & self.padding_mask) == 0:
            return recovered_full & self.logical_mask, "L1_PASSIVE"

        # 第2層: O(1) ハッシュ辞書
        syn_int = self._compute_syndrome(noisy_int)
        pair = self.syndrome_table.get(syn_int)
        if pair is not None:
            corrected_int = noisy_int
            for pos in pair:
                corrected_int ^= 1 << pos
            rec = self._project_g_decode(corrected_int)
            return rec & self.logical_mask, "L2_LOOKUP_W12"

        # 第3層: 動的 OSD ソルバー
        err_mask = self._solve_dynamic_osd(syn_int)
        corrected_int = noisy_int ^ err_mask
        rec = self._project_g_decode(corrected_int)
        return rec & self.logical_mask, "L3_OSD_W3_PLUS"


# ==============================================================================
# 動作確認 & 高速化ベンチマーク
# ==============================================================================
if __name__ == "__main__":
    t0 = time.perf_counter()
    cecc = ClassicalHybridCECC(spinor_matrix_size=64, max_lookup_weight=2)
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
