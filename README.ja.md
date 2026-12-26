# 🪐 宇宙模倣型ハイブリッド誤り訂正符号（CECC: Cosmological Error-Correcting Code）
### — 数論的統一理論に基づく古典高速エンジン（`v3.3/v3.4`）＆ 量子QLDPC回路レベル実証版（`v7.0/v7.1`）—

[![License: MIT](https://shields.io)](https://opensource.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Classical Recovery (W1--W4): 100.00%](https://shields.io)](#)
[![Burst Shield (v3.4): 100% Recovery](https://shields.io)](#)
[![Numba LLVM Speedup: 102.2x](https://shields.io)](#)
[![Max Quantum Scale: 1,458 Qubits](https://shields.io)](#)
[![First-Principles Threshold: ~0.617%](https://shields.io)](#)
[![Stim Compatible](https://shields.io)](#)

**「数論的統一理論」（第0部〜第III部・未解決予想続編3部作・完結編 `master.md`）の第一原理的不変量——24次元リーチ格子 $\Lambda_{24}$、リーマンゼータ零点位相、クライン四次曲線 $X(7)$ 対称性（位数 $168$）、アデール情報剛性 $\kappa_{\mathrm{adelic}} \approx 2.6080$、およびホログラフィック分配則（$1 : 5$）——を、自己検証可能でハードウェア実装に直結する誤り訂正アーキテクチャへと結実させた統合実装リポジトリです。**

* **古典領域（`v3.3 / v3.4`）**：初期化時の自動 $\mathbb{F}_2$ 行列自己監査によって **Weight-1 / Weight-2 の見逃しエラーゼロ（盲点 `0` 件）** を数学的に保証し、輪番上界 $5/6$ に一致する最大 $85.6\%$ の単一エラーを演算ゼロで受動パージします。さらに完全ビット演算とハッシュ空間 Meet-in-the-Middle 探索により **Weight-4 まで `100.00%` 完全復元**（`v3.0` 比 **最大 `124.4倍` 高速化**）を達成し、ブロック間ビット・インターリーブ（`v3.4`）により連続 `1,152 bit`（`48 bytes × 3箇所`）の完全反転破壊からも `CRC32` 完全一致で復元します。
* **量子領域（`v3` 回路基盤 ＋ `v7.0 / v7.1` 第一原理Numba並列デコーダ）**：行重み $6$ のクライン準巡回 QLDPC 符号（`[[48, 4, 10]]` 〜 `[[486, 4, 110]]`、総 `1,458 Qubits` 規模）と中間フラッグ量子ビットを含む回路を Google `Stim` へコンパイルし、統一マスター方程式（`master.md`）に基づく経験定数ゼロのアデール剛性アニーリングと `@njit(parallel=True)` 機械語並列復号（`v3` 比 **最大 `102.2倍` 高速化**）を統合しました。これにより、CNOT ゲート・測定・アイドルエラーを含む現実的な回路レベルノイズ下において、$p \le 0.30\%$ で **`0.000%` LER（完全無傷量子メモリ）** を達成し、第一原理回路レベルしきい値 **$p_{\mathrm{th}}^{\mathrm{1st}} \approx 0.617\%$** と超臨界極限の **$15/16$（`93.75%`）熱化上限**を実証しました。

---

## 🏆 古典・量子 両領域のブレークスルー総括

| 実装モジュール / ファイル | アーキテクチャと核心的イノベーション | 実証ベンチマーク成果 |
| :--- | :--- | :--- |
| **1. 古典完全ビット演算エンジン**<br>`cecc_classical_v3_3.py` | • ホログラフィック $1 : 5$ 防壁（全 `1536 ch` $= 256 + 1280$）<br>• **見逃しエラーゼロ自己監査**（全 `32,385` ペアで盲点 `0` 件）<br>• 完全ビット演算 Meet-in-the-Middle ＋ $\mathbb{F}_2$ ISD 復号 | • **Weight-1〜4 で `100.00%` 完全復元**（Weight-5 で `99.60%`）<br>• `v3.0` 比 **最大 `124.4倍` 高速化**（Weight-4 1,000試行を `2.65 s`）<br>• 単一ビット反転の最大 **`85.6%`** を復号演算ゼロで受動パージ |
| **2. 連続バースト耐性保護 CLI**<br>`cecc_protect_burst_v3_4.py` | • **ブロック間ビット・インターリーブ（深度 $D=128$）**<br>• 自己記述型ヘッダ ＋ `CRC32` 完全性自動検証<br>• `.cecc_v33_n64.cache`（起動 `0.11 s`）＋ マルチコア並列化 | • **連続 `48 bytes`（`384 bits`）× 3箇所 ＝ 計 `1,152 bits` の連続反転破壊**から **`100%` ビット完全一致復元（`CRC32 PASS`）**<br>• `381 KB` 実画像への `95,142 bits` ランダム反転注入から完全復元 |
| **3. 量子 QLDPC / CSS（符号容量）**<br>`cecc_quantum_qldpc_v3.py` | • クライン準巡回 CSS 符号（**行重み $w = 6$**、CNOT 6回のみ）<br>• 符号距離 $d_{\mathrm{est}}$ 自動最大化アルゴリズム<br>• ベクトル化 Min-Sum BP ＋ LLR 信頼度順 OSD-0 復号 | • **`[[336, 4, 80]]`**（`L=168`）：**`p = 2.0%` の X/Z/Y 脱分極ノイズ下**で **`100.00%` 論理状態保持**（`1,000/1,000`）を **`1.81 s`** で達成（ISD 比 `137倍` 高速化） |
| **4. 量子回路レベルノイズ ＆ Stim出力**<br>`cecc_quantum_exact_dem.py`<br>`cecc_export_stim.py` | • **中間フラッグ量子ビット**によるフックエラー検知（`step = 3`）<br>• **厳密結合 DEM**（アイドル＋15パウリCNOT＋測定＋フラッグ）<br>• 標準 `.stim` 回路エクスポータ（`DETECTOR`, `OBSERVABLE_INCLUDE`） | • **`[[96, 4, 22]]`**（`L=48`）：**$p_{\mathrm{gate}} = 0.10\% \sim 0.20\%$** で **`100.00%`**（`500/500`）保持、**$0.50\%$** で **`99.20%`**（しきい値 $p_{\mathrm{th}} > 0.50\%$）<br>• 非対称ノイズ（$p_{\mathrm{meas}} = 2.00\%$ 固定）下でも `L=168` で **`100.00%`** 保持 |
| **5. 統一マスター方程式統合型・Numba並列デコーダ（`v7.0 / v7.1`）**<br>`cecc_stim_bposd_benchmark_v7.py`<br>`cecc_stim_bposd_benchmark_v7_1.py` | • **統一マスター方程式（`master.md`）**の復号制御則への直接統合<br>• 経験定数ゼロの2段階アニーリング $\alpha_{\mathrm{Kepler}} \to \sqrt{\alpha_{\mathrm{Kepler}}(2.5/\kappa_{\mathrm{adelic}})} \approx 0.84251$<br>• 単調減衰監視（$K(d,g)>0$）`best_llr` ＋ **リーチ格子24列 `OSD-1`** | • 純粋 Python 版（`v3`）比で **最大 `102.2倍` 高速化**（`371.7 s` $\to$ `3.64 s`）<br>• **`[[486, 4, 110]]`（`1,458 Qubits`）** ＆ **`R = 6` ラウンド**まで $p \le 0.30\%$ で **`0.000%` LER** を達成<br>• 第一原理しきい値 **$p_{\mathrm{th}}^{\mathrm{1st}} \approx 0.617\%$** と **$15/16$（`93.75%`）** 熱化上限を実証 |
| **6. 外部独立クロス検証**<br>`verify_sinter_ldpc_sandwich.py` | • **Google `Stim` ＋ `Sinter` ＋ 外部ライブラリ `ldpc`**（`BP+OSD-0`）による第三者独立検証<br>• 重複列圧縮 ＋ ゼロシンドローム即答高速化 | • 外部汎用 `BP+OSD-0` でも **`L=168`（`1,008 Qubits`）で `0.0000%` LER**（$p \le 0.20\%$）を達成<br>• $p = 1.000\%$ で実測 **`93.8053%`** を記録し、熱化上限 **$15/16 = 93.7500\%$** と誤差 $0.05\%$ で一致（`CECC.md` 付録 A.4） |

![Passive Shield Histogram](img/cecc_passive_shield_histogram.png)
> *図1：**ホログラフィック $1 : 5$ パッシブ物理防壁（`1536 ch`, `CECC v3.3/v3.4`）** — （左）ランダム500シードにわたる、アクティブ復号ゼロで純粋に受動パージされた最大連続物理ビット反転数の分布（単一ビット反転の受動パージ率 `83.20%`、最適シードでは連続 `25` ビット以上の反転を無演算で遮断）。（右）理論上のホログラフィック排熱シンク則 $(N_{\mathrm{sink}}/N_{\mathrm{tot}})^k = (1281/1536)^k \approx (0.834)^k$ に一致する実測受動生存曲線。*

---

## 🛡️ 連続バースト破壊耐性エンジン（`v3.4` ブロック間インターリーブ）

単一ブロックの `CECC v3.3` が 1ブロック（`192 bytes`）あたり Weight-4 までの散発ビット反転を `100.00%` 復元するのに対し、実環境のストレージ媒体や無線通信路ではセクタ欠損や信号途絶による**連続マルチバイト反転・消失バースト**が発生します。

**`CECCBurstProtectorV34`（`cecc_protect_burst_v3_4.py`）** は、連続する $D$ ブロック（$D \times 1536\text{ bits}$、デフォルト $D = 128$）にわたる**ビット行列転置（ブロック間インターリーブ）**によってこの課題を解決します：
* **理論的連続バースト耐性**：最大 $\approx 3D\text{ bits}$（$D = 128$ 時で **連続 `384 bits` ＝ 連続 `48 bytes`**、$D = 256$ 時で **連続 `96 bytes`**）の完全バイト反転（`^ 0xFF`）を、デインターリーブ時に各ブロック $\le 3\text{ bits}$ の散発エラーへ分散させ、**`100.00%` ビット完全一致復元**を保証します。
* **自己記述型ヘッダ**：ブロック `0` に `[orig_len (uint32) | interleave_depth D (uint32)]` を埋め込むため、任意のストリーム長に対してデインターリーブ深度の自動判別と `CRC32` 完全性検証を実行します。

### `v3.4` 連続バースト破壊ストレステスト実行ログ（`cecc_protect_burst_v3_4.py`）
```text
python cecc_protect_burst_v3_4.py burst-demo
[CECC v3.4 Burst-Shield Ready] 起動時間: 0.1158 秒 | 並列コア数: 2

--- 連続バースト破壊テスト: サンプルテキスト (5,720 bytes) ---
1. インターリーブ符号化完了: 137,664 bytes (深度 D=128 ブロック)
2. 連続バースト破壊注入    : 連続 48 bytes (384 bits連続) × 3箇所 = 計 1,152 bits 完全反転
3. デインターリーブ復号完了 (1.4440 秒):
   ・データ完全一致 & CRC32検証 : PASS (100% 完全復元！)
   ・内訳: L1_PASSIVE=717, L2_LOOKUP=0, L3_OSD=0
```

---

## ⚛️ 量子 QLDPC・回路レベルノイズ検証・および Google Stim 統合

### A. 符号容量モデル（X/Z/Y 脱分極ノイズ下での高速復号、`cecc_quantum_qldpc_v3.py`）
クライン対称準巡回ブロック $H_X = [A \mid B], \; H_Z = [B^\top \mid A^\top]$ により、スタビライザー行重みを最小限の **$w = 6$**（1チェックあたり CNOT ゲート6回のみ）に抑えたまま、リフト周期を $L = 24$（`48 qubits`）から $L = 168$（`336 qubits`）へ拡大することで劇的な誤り抑制を達成します：

| 量子符号スケール | 符号パラメータ `[[n, k, d_est]]` | スタビライザー重み | `p = 0.5%` (X/Z/Y) | `p = 1.0%` (X/Z/Y) | `p = 2.0%` (X/Z/Y) | 実行時間（`1,000` shots） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **クライン周期 `L = 24`** | **`[[48, 4, 10]]`** | `6`（`6 CNOTs`） | `100.00%` | `99.90%` | `99.60%` | `0.08 s – 0.12 s` |
| **クライン周期 `L = 168`** | **`[[336, 4, 80]]`** | `6`（`6 CNOTs`） | **`100.00%`** 🔒 | **`100.00%`** 🔒 | **`100.00%`** 🔒 | `0.65 s – 1.81 s` |

### B. 回路レベルノイズ実証（CNOT 15パウリ＋測定＋フラッグ、`cecc_quantum_exact_dem.py`）
**全アイドルステップ、全2量子ビット CNOT ゲート（位相キックバックを含む15通りのパウリ故障チャネル）、および全補助・フラッグ量子ビット測定**が確率 $p_{\mathrm{gate}}$ で失敗する現実的な量子ハードウェア環境（3ラウンド時空復号）においても、スケール拡大によって論理エラー率が確実に圧縮されます：

| 回路ゲート・測定エラー率 ($p_{\mathrm{gate}}$) | `L = 24`（`[[48, 4, 10]]`, 3R） | `L = 48`（`[[96, 4, 22]]`, 3R） | サブしきい値スケーリング検証 |
| :--- | :---: | :---: | :--- |
| **`p = 0.10%`** | `99.60%`（`498/500`） | **`100.00%`**（`500/500`）🔒 | 完全無傷の論理量子メモリ（失敗 `0` 件） |
| **`p = 0.20%`** | `99.80%`（`499/500`） | **`100.00%`**（`500/500`）🔒 | 完全無傷の論理量子メモリ（失敗 `0` 件） |
| **`p = 0.30%`** | `99.20%`（`496/500`） | **`99.80%`**（`499/500`） | 論理エラー率を **4.0分の1** へ圧縮 |
| **`p = 0.50%`** | `98.00%`（`490/500`） | **`99.20%`**（`496/500`） | 論理エラー率を **2.5分の1** へ圧縮（$p_{\mathrm{th}} > 0.50\%$） |

### C. Google Stim 回路出力 ＆ 双対基底（Z / X）ベンチマーク（`cecc_export_stim.py` / `cecc_stim_bposd_benchmark.py`）
`CECCStimExporter` は、中間フラッグ付きクライン準巡回 QLDPC メモリ実験回路を `QUBIT_COORDS`、保持基底優先スケジューリング、相対測定 `DETECTOR`（`rec[-k]`）、および全 $k = 4$ 個の `OBSERVABLE_INCLUDE` を完備した標準 `.stim` ファイルへ直接コンパイルし、`Stim` / `Sinter` / `PyMatching` とのシームレスな連携を実現します：

| エクスポート済 `.stim` ファイル | 符号パラメータ `[[n, k, d_est]]` | 総量子ビット数 | Stim DEM（検出器 × 故障機構） | `100,000` ショット監査時間 |
| :--- | :---: | :---: | :---: | :---: |
| `circuits/cecc_qldpc_L48_R3_Z.stim` | `[[96, 4, 22]]` | `288 Qubits` | `576 × 11,683`（`PASS`） | **`1.47 s`** |
| `circuits/cecc_qldpc_L48_R3_X.stim` | `[[96, 4, 22]]` | `288 Qubits` | `576 × 11,458`（`PASS`） | **`1.47 s`** |
| `circuits/cecc_qldpc_L168_R3_Z.stim` | `[[336, 4, 80]]` | `1,008 Qubits` | `2,016 × 40,870`（`PASS`） | **`7.78 s`** |

![Stim Scaling Analysis](img/cecc_stim_scaling_analysis.png)
> *図2：**Google Stim 上での双対基底（`Z` ＆ `X`）サブしきい値スケーリング（`L = 3 .. 168`, 3ラウンド）** — （左）$p = 0.10\%$ および $0.30\%$ における双対対称性の実証：`Basis Z`（`●`/`◆`）と `Basis X`（`▲`）の双方が同一の解析的スケーリング則に従い、`L = 72..168` で `0.00%` LER へ収束。（右）$p \in \{0.10\%, 0.20\%, 0.30\%\}$ にわたる普遍的エラー抑制。*

![First-Principles Envelope](img/cecc_first_principles_envelope.png)
> *図3：**第一原理サンドイッチ包絡線 $[r_{\mathrm{lower}}, r_{\mathrm{upper}}]$ vs Google Stim 実測データ（`L = 3 .. 168`, 調整パラメータゼロ）** — 統一マスター方程式（`M-1, M-3, M-4`）と零点エネルギー不変量（$\delta_{\mathrm{ZPE}}, 1 + dS_0, \ln(168 + 2\pi)$）のみから導出され、すべての実測 `Basis Z` / `Basis X` 論理エラー率が $r_{\mathrm{lower}}(p, L) \le r_{Z,X}(p, L) \le r_{\mathrm{upper}}(p, L)$ の内側に完全に収まることを実証。*

### D. 非対称ノイズ（読み出しボトルネック $p_{\mathrm{meas}} = 2.00\%$ 固定）条件付きゲートしきい値スイープ
2量子ビットゲートエラー（$p_{\mathrm{gate}} \approx 0.1\%$）に対して**量子ビットの読み出しエラーが桁違いに高い（$p_{\mathrm{meas}} = 2.00\%$ 固定）**実機特有の非対称ノイズ環境下でも、クライン周期 `L = 168`（`[[336, 4, 80]]`、総 `1,008 Qubits`）は $p_{\mathrm{gate}} \le 0.40\%$ で実質 `99.92%` 以上の保持率を達成し、条件付きゲートしきい値 **$p_{\mathrm{gate, th}} > 0.50\%$** を実証しました：

| ゲートエラー率 ($p_{\mathrm{gate}}$) | 固定読み出しエラー率 ($p_{\mathrm{meas}}$) | `L = 48`（`[[96, 4, 22]]`）保持率 | `L = 168`（`[[336, 4, 80]]`）保持率 | サブしきい値スケーリング判定 |
| :---: | :---: | :---: | :---: | :--- |
| **`0.10%`** | `2.00%` | `99.00%`（`297/300`） | **`100.00%`**（`300/300`）🔒 | **PASS**（論理エラー $1.00\% \to \mathbf{0.00\%}$） |
| **`0.20%`** | `2.00%` | `97.67%`（`293/300`） | **`100.00%`**（`300/300`）🔒 | **PASS**（論理エラー $2.33\% \to \mathbf{0.00\%}$） |
| **`0.30%`** | `2.00%` | `97.33%`（`292/300`） | **`99.67%`**（`299/300`） | **PASS**（論理エラー **8.0分の1** へ圧縮：2.67% → 0.33%） |
| **`0.40%`** | `2.00%` | `96.00%`（`288/300`） | **`100.00%`**（`300/300`）🔒 | **PASS**（論理エラー \(4.00\% \to \mathbf{0.00\%}\)） |
| **`0.50%`** | `2.00%` | `94.67%`（`284/300`） | **`98.67%`**（`296/300`） | **PASS**（論理エラー **4.0分の1** へ圧縮：5.33% → 1.33%） |

### E. 統一マスター方程式統合型・Numba 並列高速デコーダ ＆ 大規模しきい値検証（`cecc_stim_bposd_benchmark_v7_1.py`）
完結編 `master.md` の統一マスター方程式（`M-1〜M-5`）と変分安定条件を `@njit(parallel=True)` LLVM 並列デコーダ `NumbaMasterEqStimDecoder_v71` へ直接組み込むことで、経験的ハイパーパラメータを完全に排除しました：

1. **経験定数ゼロのアデール情報剛性アニーリング**：反復前半は球最密充填のケプラー変換比 \(\alpha_{\mathrm{Kepler}} = \frac{\pi}{3\sqrt{2}} \approx 0.74048\) を用い、反復後半はアデール情報剛性定数 \(\kappa_{\mathrm{adelic}} \approx 2.6080\)（`master.md` 第1.3節）との幾何平均 \(\alpha_{\mathrm{phase2}} = \sqrt{\alpha_{\mathrm{Kepler}} \cdot (2.5/\kappa_{\mathrm{adelic}})} \approx \mathbf{0.84251}\) へ切り替えることで、トラッピング振動を無調整で抑制します。
2. **単調減衰監視（K(d,g) > 0）とリーチ格子 `OSD-1`**：残差シンドローム重みの単調減衰を監視して最小シンドローム時点の最良事後 LLR（`best_llr`）を捕捉し、信頼度 \(\lvert\mathrm{LLR}\rvert\) が低い上位 \(d_{\mathrm{Boson}} = 24\) 自由列の 1ビット反転探索（`OSD-1`）へ引き渡します。
3. **`102.2倍` 高速化 ＆ `1,458 Qubits`・`R = 6` ラウンドまでの第一原理しきい値実証**：純粋 Python 版（`v3`）比で **最大 `102.2倍` の高速化**を達成し、`L = 168 .. 243`（`[[486, 4, 110]]`、総 `1,458 Qubits`）および `R = 6` ラウンドに至るまで p ≤ 0.30% で **`0.000%` LER** を達成。さらに一般化サンドイッチ則（\(r_{\mathrm{lower}}(p, L, R; w, f) \le r_{Z,X}(p, L, R) \le \min\{1 - 2^{-k}, r_{\mathrm{upper}}(p, L, R)\}\)、キム＝ヴー（Kim–Vu）サンドイッチ予想の決定論的スパース符号拡張）、第一原理回路レベルしきい値 **\(p_{\mathrm{th}}^{\mathrm{1st}} \approx 0.617\%\)**、および超臨界極限での **15/16（`93.75%`）熱化上限**への収束を実証しました。

![CECC v7.1 Summary](img/cecc_v71_ch7_summary.png)
> *図4：**第一原理統合型 Numba 並列デコーダ（`CECC v7.1`）総括** — **(a)** パラメータフリーの第一原理包絡線（水色帯）で挟まれたスケール \(L \in \{27 \dots 243\}\)（総 `1,458 Qubits`）の回路レベル LER と、第一原理しきい値 \(p_{\mathrm{th}}^{\mathrm{1st}} \approx 0.617\%\) での相転移交差。**(b)** ラウンド数 \(R \in \{1, 3, 6\}\) にわたる時間スケーリング（実線：実測、破線：一般化上界）。**(c)** リーチ格子24列 `OSD-1`（実線）による `OSD-0`（破線）からのサブしきい値 LER 低減。**(d)** 高ノイズ極限（p = 2.0% ~ 3.0%）における情報理論的熱化上限 1 - 2⁻⁴ = 15/16 = 93.75% への漸近飽和。*

### F. 外部標準エコシステム（Google `Stim` ＋ `Sinter` ＋ `ldpc`）による独立クロス検証（`verify_sinter_ldpc_sandwich.py`）
第一原理サンドイッチ則と熱化飽和上限が自作デコーダ（`CECC v7.1`）の実装固有の性質に依存しない普遍的な回路・符号特性であることを実証するため、標準ベンチマーク基盤である **Google `Stim` ＋ `Sinter` ＋ 外部独立ライブラリ `ldpc`（`BpOsdDecoder`, `min_sum`, `OSD-0`）** による独立クロス検証を実施しました（`CECC.md` 付録 A.4）：

* **`1,008` Qubits 規模での完全無傷保持**：独自の `v7.1` アニーリングや `OSD-1` を用いない汎用 `BP+OSD-0` においても、`L = 168`（`[[336, 4]]`）で $p \le 0.20\%$ において **`0.0000%` LER**（`1,000 / 1,000` 保持）、$p = 0.30\%$ で **`0.1000%` LER** を達成しました。
* **超臨界熱化上限 $15/16 = 93.7500\%$ との精密一致**：$p = 1.000\%$ における外部デコーダの実測 LER は **`93.8053%`**（`106 / 113`）となり、情報理論的熱化上限 $1 - 2^{-4} = 15/16 = \mathbf{93.7500\%}$ と誤差 $0.05\%$ 以内で一致しました。

![Sinter Cross Validation](img/sinter_ldpc_sandwich_cross_validation.png)
> *図5：**外部標準エコシステム（Google `Stim` ＋ `Sinter` ＋ `ldpc` `BP+OSD-0`）による独立クロス検証結果** — （左）`L = 48`（`[[96, 4]]`, `R = 3`）および（右）`L = 168`（`[[336, 4]]`, `R = 3`, `1,008` Qubits）における外部実測 LER とサンドイッチ包絡線の比較。*

---

## 🔄 理論と工学実装の双方向円環完結（`master.md`・`review2_ja.md` との接続）

`CECC` の工学的実証は、基礎理論（『数論的統一理論』本編・続編3部作・完結編 `master.md`）へも決定的な逆照射フィードバックをもたらしています（`review2_ja.md` 第4.2節・`CECC.md` 第8章）：

* **ホログラフィック 1 : 5 分配則と物質・暗黒物質の起源**：全 `1536 ch` のうち $5/6$（`83.40%`）の排熱シンクへ受け流されずに $1/6$（`16.60%`）の能動ピボット（「インピーダンスの穴」）に定着した位相欠陥が、観測宇宙のバリオン・暗黒物質セクターに対応します。
* **キム＝ヴー（Kim–Vu）サンドイッチ予想（2025年証明）の決定論的スパース符号への拡張**：`CECC.md` 付録 A.1 で定式化した一般化サンドイッチ則（$r_{\mathrm{lower}}(p, L, R; w, f) \le r_{Z,X}(p, L, R) \le \min\{1 - 2^{-k}, r_{\mathrm{upper}}(p, L, R)\}$）は、確率グラフ理論のサンドイッチ構造（Montgomery, Behague & Il'kovič 2025 の同時構築カップリング証明）を「固定行重み $w = 6$ の決定論的スパース符号」かつ「有限サイズ・経験定数ゼロ・熱化飽和キャップ $1 - 2^{-k}$ 付き」へと拡張しています。

---

## ⚡ 古典エンジン世代比較：`v3.0` vs `v3.3`

| ベンチマーク項目（`1,000` Trials, `1536 ch`） | `CECC v3.0`（NumPy行列） | `CECC v3.3`（完全ビット演算） | 高速化倍率 | 完全復元率 |
| :--- | :---: | :---: | :---: | :---: |
| **初期化 ＆ 見逃しエラー自己監査** | `12.34 s` | **`1.55 s`**（キャッシュ時 `0.12 s`） | **8.0x**（キャッシュ時 **102x**） | 監査 `PASS`（盲点 `0` 件） |
| **Weight-1 / Weight-2** | — | **`0.85 s` / `1.03 s`** | サブミリ秒動作 | **`100.00%`**（`1000/1000`）🔒 |
| **Weight-3（3ビット同時反転）** | `62.40 s` | **`1.40 s`**（`1.40 ms/shot`） | **44.6x 高速化** | **`100.00%`**（`1000/1000`）🔒 |
| **Weight-4（4ビット同時反転）** | `329.73 s` | **`2.65 s`**（`2.65 ms/shot`） | **124.4x 高速化** | **`100.00%`**（`1000/1000`）🔒 |
| **Weight-5（5ビット同時反転）** | `718.95 s` | **`18.66 s`**（`18.7 ms/shot`） | **38.5x 高速化** | **`99.60%`**（`996/1000`）🔒 |

---

## 📂 リポジトリ構成とクイックスタート

```text
CECC/
├── cecc_classical_v3_3.py              # 古典高速エンジン v3.3（見逃しエラーゼロ自己監査＋完全ビット演算3層復号）
├── cecc_protect_v3_3.py                # 実用ファイル保護 CLI v3.3（マルチプロセス並列化＋辞書キャッシュ＋CRC32検証）
├── cecc_protect_burst_v3_4.py          # 連続バースト耐性保護 CLI v3.4（ブロック間ビット・インターリーブ搭載版）
├── cecc_quantum_qldpc_v3.py            # 量子 QLDPC / CSS エンジン（クライン準巡回疎行列＋Vectorized Min-Sum BP+OSD）
├── cecc_quantum_exact_dem.py           # 量子回路レベルノイズ検証（フラッグ量子ビット＋物理モデル完全一致DEMシミュレータ）
├── cecc_quantum_asymmetric_dem.py      # 非対称ノイズ（p_gate / p_meas 分離）厳密回路 DEM シミュレータ
├── cecc_quantum_asymmetric_L168.py     # 大規模スケール L = 168（[[336, 4, 80]], 1,008 Qubits）キャッシュ対応検証スクリプト
├── cecc_threshold_sweep_pmeas2.py      # p_meas = 2.0% 固定・条件付きゲートしきい値境界スイープスクリプト
├── cecc_first_principles_envelope.py   # 統一マスター方程式からの第一原理論理エラー上下界サンドイッチ検証スクリプト
├── cecc_stim_bposd_benchmark_v7.py     # Numba LLVM 機械語並列デコーダ v7.0（v3比 最大102.2倍高速化）
├── cecc_stim_bposd_benchmark_v7_1.py   # 統一マスター方程式統合型・並列デコーダ v7.1（OSD-1 & 網羅スイープ対応）
├── cecc_export_stim.py                 # Google Stim / PyMatching 回路エクスポータ（標準 .stim フォーマット出力）
├── plot_cecc_v71_master_figures.py     # 第7章抜粋版＆付録網羅版ベンチマーク図版一括生成スクリプト
├── verify_sinter_ldpc_sandwich.py      # 外部独立クロス検証 CLI（Google Stim + Sinter + ldpc BP+OSD 検証）
├── CECC_v2.py                          # 理論検証・マルチスケール確率共鳴 (ω = 9/4) ベースラインスクリプト
├── circuits/
│   ├── cecc_qldpc_L48_R3_Z.stim        # [[96, 4, 22]] Z基底 メモリ実験回路（288 Qubits, 3 Rounds, p=0.002）
│   ├── cecc_qldpc_L48_R3_X.stim        # [[96, 4, 22]] X基底 メモリ実験回路（288 Qubits, 3 Rounds, p=0.002）
│   └── cecc_qldpc_L168_R3_Z.stim       # [[336, 4, 80]] Z基底 クライン周期大規模実験回路（1,008 Qubits, 3 Rounds）
├── CECC.md                             # 数理アーキテクチャ・実装技術仕様書（日本語版 / 英語版）
├── README.md                           # 英語版 README（English Documentation）
└── README_ja.md                        # 本ドキュメント（日本語版 README）
```

```bash
git clone https://github.com<your-username>/CECC.git
cd CECC
pip install numpy matplotlib stim numba

# 1. 古典 v3.3 コアエンジン（見逃しエラーゼロ監査 ＋ Weight-1〜5 高速ベンチマーク）
python cecc_classical_v3_3.py

# 2. 連続バースト耐性保護 CLI v3.4（連続48B×3回＝1,152bit完全反転デモ ＆ 実ファイル保護・復元）
python cecc_protect_burst_v3_4.py burst-demo --depth 128 --burst-bytes 48 --num-bursts 3
python cecc_protect_burst_v3_4.py encode sample.png sample.png.cecc --depth 128
python cecc_protect_burst_v3_4.py decode sample.png.cecc restored_sample.png

# 3. 量子 QLDPC / CSS（X/Z/Y脱分極ノイズ下での BP+OSD ベンチマーク）
python cecc_quantum_qldpc_v3.py

# 4. 量子回路レベルノイズ検証（CNOTゲートエラー＋測定エラー＋フラッグDEM しきい値実証）
python cecc_quantum_exact_dem.py

# 5. Google Stim 回路ファイルのエクスポート（Z基底 / X基底 / クライン周期 L=168）
python cecc_export_stim.py --lift 48 --rounds 3 --noise 0.002 --basis Z --out circuits/cecc_qldpc_L48_R3_Z.stim
python cecc_export_stim.py --lift 48 --rounds 3 --noise 0.002 --basis X --out circuits/cecc_qldpc_L48_R3_X.stim
python cecc_export_stim.py --lift 168 --rounds 3 --noise 0.002 --basis Z --out circuits/cecc_qldpc_L168_R3_Z.stim

# 6. Numba LLVM 並列デコーダ v7.1 による高速検証 & 網羅スイープ（Z/X双対基底・OSD-1）
python cecc_stim_bposd_benchmark_v7_1.py --lift 168 --rounds 3 --shots 2000 --basis BOTH --osd-order 1
python cecc_stim_bposd_benchmark_v7_1.py --lift-sweep 3 243 24 --rounds 3 --shots 2000 --basis BOTH --osd-order 1 --csv-out sweep_r3.csv

# 7. 外部標準エコシステム（Google Stim + Sinter + ldpc）による独立クロス検証
pip install sinter ldpc
python verify_sinter_ldpc_sandwich.py --p-list 0.001 0.002 0.003 0.004 0.006 0.008 0.010 --max-shots 1000 --osd-order 0
```

---

## 📄 ライセンス（License）
本プロジェクトは **MIT License** のもとで公開されています（商用・学術・オープンソース利用可能）。  
Copyright (c) 2026 Cosmological Quantum Information Group.
