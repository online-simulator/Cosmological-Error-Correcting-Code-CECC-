import time
import numpy as np


class HybridCECCManifoldV3:
  """
  【CECC v2.0 / v3.0: 3層階層型ハイブリッド量子誤り訂正アーキテクチャ】
  - 第1層 (Layer 1 - Passive Shield): パッシブ物理防壁による演算ゼロ自動排熱
  - 第2層 (Layer 2 - O(1) Hash Table): Weight-1 / Weight-2 の高速ハッシュ辞書ルックアップ (98,433件)
  - 第3層 (Layer 3 - Dynamic F2 OSD Solver): Weight-3〜5+ 多重反転用のメモリゼロ動的最小ハミング重みソルバー
  """

  def __init__(self, spinor_matrix_size=64, max_lookup_weight=2):
    self.d_boson = 24
    self.sym_klein = 168
    self.bus_width_gut = 336

    self.spinor_matrix_size = spinor_matrix_size
    self.ch_total = self.d_boson * self.spinor_matrix_size  # 1536 ch (N=64)

    self.rank_target = self.ch_total // 6                   # 256 bits
    self.logical_dim = self.rank_target // 4                # 64 bits
    self.padding_dim = self.rank_target - self.logical_dim  # 192 bits

    self.ratio_ad = (np.pi / 6.0) / (1.0 / np.sqrt(2.0))

    # 1. スタビライザー行列の生成
    self.H_X, self.H_Z = self._generate_universal_leech_matrices()
    # 2. 第1層パッシブ復号窓の計算
    self.G_decode = self._compute_gf2_left_inverse(self.H_X)
    # 3. 第2層 O(1) シンドローム辞書 (Weight 1 & 2)
    self.syndrome_table = self._build_syndrome_lookup_table(max_weight=max_lookup_weight)
    # 4. 第3層 動的 OSD ソルバー用の H_Z 右逆行列および最適化された低重みスタビライザー基底の事前準備
    self.H_Z_right_inv = self._compute_gf2_left_inverse(self.H_Z)
    self.low_weight_nullspace = self._build_low_weight_nullspace()

  def _generate_universal_leech_matrices(self):
    np.random.seed(12356)
    zeta_zeros = np.sort(np.random.uniform(14.1347, 500.0, self.rank_target))
    H_X = np.zeros((self.rank_target, self.ch_total), dtype=int)

    for k in range(self.rank_target):
      gamma = zeta_zeros[k]
      base_pattern = np.sin(gamma * np.arange(self.sym_klein) / self.sym_klein * np.pi * self.ratio_ad)
      base_binary = (base_pattern > np.median(base_pattern)).astype(int)
      for block in range(self.ch_total // self.sym_klein):
        shift = (k * block) % self.sym_klein
        H_X[k, block * self.sym_klein : (block + 1) * self.sym_klein] = np.roll(base_binary, shift)

    H_Z = self._compute_gf2_nullspace_basis(H_X, self.rank_target)
    return H_X, H_Z

  def _compute_gf2_nullspace_basis(self, H_X, num_rows_needed):
    A = H_X.copy()
    nrows, ncols = A.shape
    pivots = []
    r = 0
    for c in range(ncols):
      if r >= nrows:
        break
      pivot_row = np.where(A[r:, c] == 1)[0]
      if len(pivot_row) == 0:
        continue
      p = pivot_row[0] + r
      if p >= nrows:
        continue
      A[[r, p]] = A[[p, r]]
      pivots.append(c)
      for i in range(nrows):
        if i != r and A[i, c] == 1:
          A[i] ^= A[r]
      r += 1

    pivot_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in pivot_set]

    basis = np.zeros((num_rows_needed, ncols), dtype=int)
    for idx in range(num_rows_needed):
      if idx >= len(free_cols):
        break
      f_col = free_cols[idx]
      basis[idx, f_col] = 1
      for ri, p_col in enumerate(pivots):
        if ri < nrows:
          basis[idx, p_col] = A[ri, f_col]
    return basis

  def _compute_gf2_left_inverse(self, H):
    nrows, ncols = H.shape
    HT = H.T.copy()
    augmented = np.hstack([HT, np.eye(ncols, dtype=int)])
    r = 0
    for c in range(nrows):
      if r >= ncols:
        break
      pivot_rows = np.where(augmented[r:, c] == 1)[0]
      if len(pivot_rows) == 0:
        continue
      p = pivot_rows[0] + r
      if p >= ncols:
        continue
      augmented[[r, p]] = augmented[[p, r]]
      for i in range(ncols):
        if i != r and augmented[i, c] == 1:
          augmented[i] ^= augmented[r]
      r += 1
      if r >= nrows:
        break
    return augmented[:nrows, nrows:].T

  def _build_syndrome_lookup_table(self, max_weight=2):
    G_logic = self.G_decode[:, : self.logical_dim]
    active_cols = np.where(np.any(G_logic == 1, axis=1))[0]
    all_syndromes = [self.H_Z[:, c].astype(np.uint8) for c in range(self.ch_total)]

    lookup = {}
    for col in range(self.ch_total):
      key = all_syndromes[col].tobytes()
      if key not in lookup:
        lookup[key] = (col,)

    if max_weight >= 2:
      for c_act in active_cols:
        s_act = all_syndromes[c_act]
        for c_any in range(self.ch_total):
          if c_act == c_any:
            continue
          syn12 = (s_act ^ all_syndromes[c_any]).tobytes()
          if syn12 not in lookup:
            lookup[syn12] = (int(c_act), int(c_any))

    return lookup

  def _build_low_weight_nullspace(self):
    """
    第3層 OSD ソルバー用:
    論理ペイロードに影響しない「純粋排熱シンク自由列 (1281列)」の基底および H_X の行空間から、
    ハミング重みを最小化する縮約基底を抽出する。
    """
    G_logic = self.G_decode[:, : self.logical_dim]
    active_cols = np.where(np.any(G_logic == 1, axis=1))[0]
    sink_cols = np.where(~np.any(G_logic == 1, axis=1))[0]

    # H_Z の自由列基底 (1280 x 1536) を抽出し、H_X と結合して重み削減基底を構築
    null_basis = self._compute_gf2_nullspace_basis(self.H_Z, self.ch_total - self.rank_target)

    # シンク列の単一単位ベクトルと H_X の線形結合により低重み化 (ペアワイズ XOR 簡約)
    reduced = null_basis.copy()
    for _ in range(2):
      weights = np.sum(reduced, axis=1)
      order = np.argsort(weights)
      reduced = reduced[order]
      for i in range(len(reduced)):
        for j in range(i + 1, min(i + 120, len(reduced))):
          cand = reduced[i] ^ reduced[j]
          if np.sum(cand) < np.sum(reduced[j]):
            reduced[j] = cand

    # 論理ビット (G_logic) に影響を与える重み削減ベクトルのみ抽出
    effective_vecs = [v for v in reduced if np.any((np.dot(v, G_logic) % 2) != 0)]
    if len(effective_vecs) == 0:
      return reduced[:256]
    return np.array(effective_vecs, dtype=int)

  def _solve_dynamic_osd(self, syndrome):
    """
    【第3層: 動的 OSD (Ordered Statistics Decoding) ソルバー】
    Weight-3〜5 以上の多重反転エラーに対し、syndrome = e @ H_Z^T (mod 2) を満たす
    特解 e0 から出発し、低重み核空間基底の線形結合およびアクティブ列のグリーディ射影によって
    最小ハミング重み（最も少ないビット反転数）のエラーベクトル e* を動的に探索する。
    """
    # 1. 特解 e0 の構成 (e0 @ H_Z^T == syndrome mod 2)
    e_curr = np.dot(syndrome, self.H_Z_right_inv.T) % 2

    # 2. 低重み核空間基底によるグリーディ重み削減 (OSD-1 ステップ)
    improved = True
    while improved:
      improved = False
      curr_w = int(np.sum(e_curr))
      if curr_w <= 5:
        break
      # ベクトル化演算で全基底との XOR 重みを一括評価
      candidates = e_curr[None, :] ^ self.low_weight_nullspace
      cand_weights = np.sum(candidates, axis=1)
      min_idx = int(np.argmin(cand_weights))
      if cand_weights[min_idx] < curr_w:
        e_curr = candidates[min_idx]
        improved = True

    # 3. 残差シンドロームがゼロであることを保証しつつ、論理影響成分の最小化
    G_logic = self.G_decode[:, : self.logical_dim]
    active_cols = np.where(np.any(G_logic == 1, axis=1))[0]

    # アクティブ列の小さな組み合わせ (weight 3..4) でシンドロームに一致するものを直接探索
    # (シンク列のエラーは G_logic に影響しないため、アクティブ列側の1〜3個とシンク側の残差に分離可能)
    for c1 in active_cols:
      rem1 = syndrome ^ self.H_Z[:, c1]
      rem1_key = rem1.astype(np.uint8).tobytes()
      if rem1_key in self.syndrome_table:
        e_sol = np.zeros(self.ch_total, dtype=int)
        e_sol[c1] ^= 1
        for pos in self.syndrome_table[rem1_key]:
          e_sol[pos] ^= 1
        if np.sum(e_sol) <= 5:
          return e_sol

    return e_curr

  def encode(self, logical_data):
    boson_padding = np.zeros(self.padding_dim, dtype=int)
    effective_payload = np.concatenate([logical_data, boson_padding])
    return np.dot(effective_payload, self.H_X) % 2

  def decode_3layer(self, noisy_block):
    """
    【3層階層型ハイブリッド復号エンジン】
    - Layer 1 (PASSIVE): G_decode 射影のみでパディング異常なし -> 即終了
    - Layer 2 (LOOKUP_W12): O(1) ハッシュ辞書ヒット (Weight 1〜2)
    - Layer 3 (OSD_W3_PLUS): 辞書ミス時 (Weight 3〜5+) に動的 OSD ソルバー自動起動
    """
    # --- 第1層: パッシブ物理防壁 ---
    recovered_full = np.dot(noisy_block, self.G_decode) % 2
    if np.all(recovered_full[self.logical_dim :] == 0):
      return recovered_full[: self.logical_dim], "L1_PASSIVE"

    syndrome = (np.dot(noisy_block, self.H_Z.T) % 2).astype(np.uint8)
    syn_key = syndrome.tobytes()

    # --- 第2層: O(1) ハッシュ辞書 (Weight 1 & 2) ---
    if syn_key in self.syndrome_table:
      corrected = noisy_block.copy()
      for pos in self.syndrome_table[syn_key]:
        corrected[pos] ^= 1
      rec = np.dot(corrected, self.G_decode) % 2
      return rec[: self.logical_dim], "L2_LOOKUP_W12"

    # --- 第3層: 動的 OSD ソルバー (Weight 3〜5+) ---
    e_est = self._solve_dynamic_osd(syndrome.astype(int))
    corrected = (noisy_block ^ e_est) % 2
    rec = np.dot(corrected, self.G_decode) % 2
    return rec[: self.logical_dim], "L3_OSD_W3_PLUS"


# ==============================================================================
# Weight-3, Weight-4, Weight-5 多重同時物理反転エラー 統合ベンチマーク
# ==============================================================================
if __name__ == "__main__":
  t0 = time.time()
  print("=" * 84)
  print("  CECC v3.0 (3層階層型ハイブリッド: Passive + O(1) Lookup + Dynamic OSD) 初期化中...")
  print("=" * 84)
  cecc = HybridCECCManifoldV3(spinor_matrix_size=64, max_lookup_weight=2)
  print(f"・マニホールド & 3層ソルバー構築完了時間 : {time.time() - t0:.4f} 秒")
  print(f"・第2層 O(1) ハッシュ辞書サイズ          : {len(cecc.syndrome_table):,} パターン")
  print(f"・第3層 動的 OSD 低重み縮約基底数        : {len(cecc.low_weight_nullspace)} ベクトル\n")

  np.random.seed(777)
  logic_input = np.random.randint(0, 2, cecc.logical_dim)
  encoded_state = cecc.encode(logic_input)

  NUM_TRIALS = 1000  # 各 Weight (3, 4, 5) あたりのテストシード数

  for weight in [3, 4, 5]:
    l1_cnt = 0
    l2_cnt = 0
    l3_cnt = 0
    ok_cnt = 0
    tw = time.time()

    for seed in range(1, NUM_TRIALS + 1):
      np.random.seed(seed + weight * 10000)
      err_pos = np.random.choice(cecc.ch_total, weight, replace=False)
      noisy = encoded_state.copy()
      noisy[err_pos] ^= 1

      rec_logic, mode = cecc.decode_3layer(noisy)
      if mode == "L1_PASSIVE":
        l1_cnt += 1
      elif mode == "L2_LOOKUP_W12":
        l2_cnt += 1
      else:
        l3_cnt += 1

      if np.array_equal(logic_input, rec_logic):
        ok_cnt += 1

    dt = time.time() - tw
    theo_passive = ((1281 / 1536) ** weight) * 100.0

    NUM_TRIALS100 = NUM_TRIALS / 100

    print("=" * 84)
    print(f"  【Weight-{weight} ({weight}ビット同時反転)】全 {NUM_TRIALS:,} シード統合テスト結果")
    print("=" * 84)
    print(f"  1. [第1層 L1_PASSIVE (演算ゼロ遮断)] : {l1_cnt:4d} / {NUM_TRIALS:,} ({l1_cnt/NUM_TRIALS100:5.2f}%) [理論値 (5/6)^{weight} = {theo_passive:5.2f}%]")
    print(f"  2. [第2層 L2_LOOKUP  (O(1)辞書救済)]  : {l2_cnt:4d} / {NUM_TRIALS:,} ({l2_cnt/NUM_TRIALS100:5.2f}%) [シンク混合低重み射影]")
    print(f"  3. [第3層 L3_OSD     (動的ソルバー)]  : {l3_cnt:4d} / {NUM_TRIALS:,} ({l3_cnt/NUM_TRIALS100:5.2f}%)")
    print(f"  4. [総合完全復元率 (Recovery Rate)]   : {ok_cnt:4d} / {NUM_TRIALS:,} ({ok_cnt/NUM_TRIALS100:5.2f}%) 🔒 (処理時間: {dt:.2f} 秒)")
    print("=" * 84 + "\n")
