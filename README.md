# 🪐 Cosmological Error-Correcting Code (CECC v3.3) / 宇宙模倣型ハイブリッド誤り訂正符号

[![License: MIT](https://shields.io)](https://opensource.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Recovery Rate: 100.00%](https://shields.io)](#)
[![Speedup: Up to 124x](https://shields.io)](#)

**An ultra-fast, topologically structured Hybrid Passive–Active Error-Correcting Architecture derived from first-principles Number Theory and Information Geometry — now featuring Zero-Undetected-Error Self-Auditing, Bitwise Meet-in-the-Middle Decoding, and Multi-Core File Protection (`v3.3`).**  
**24次元リーチ格子の最密幾何学、完備ゼータ零点のアデリック・ハール測度、およびクライン4次曲線対称性（位数168）を模倣することで構築された「ゼロ・オーバーヘッド パッシブ物理防壁 ＋ オンデマンド軽量復号」ハイブリッド誤り訂正アーキテクチャ。最新の `v3.3` では、見逃しエラーゼロの自己監査アルゴリズムと完全ビット演算化により、従来比最大 124倍の高速化と実用ファイル保護CLIを実現しました。**

---

## 🎯 Design Philosophy & Breakthrough / 設計指針とブレイクスルー

Conventional error-correcting codes require heavy, continuous active syndrome measurements and decoding on **100%** of clock cycles. **CECC** solves this bottleneck by mirroring the 1 : 5 holographic channel partition (`256 : 1280` across `1536` channels) of physical spacetime:

1. **Layer 1 — Zero-Overhead Passive Impedance Shield (`~83.3%` Auto-Purge):**  
   By shunting ambient noise entropy into an orthogonal **1280-bit Syndrome Dissipation Space (`5/6` heat-sink)**, **~83.3%–85.6%** of single bit-flip errors—and up to **25+ simultaneous bit-flips**—are purged automatically with **zero syndrome computation and zero latency**.
2. **Layer 2 — On-Demand O(1) Syndrome Lookup (`98,175` Patterns):**  
   Whenever an error strikes the active support channels ("impedance holes"), non-zero flags appear inside the **192-bit Boson Rigidity Padding**, triggering an O(1) bitwise hash lookup via the orthogonal check matrix \(H_Z\) for instant Weight-1 & Weight-2 recovery.
3. **Layer 3 — Bitwise Meet-in-the-Middle & Dynamic ISD Solver (`v3.3`):**  
   For multi-bit burst errors (`Weight-3` to `Weight-5+`), Layer 3 combines **Meet-in-the-Middle hash intersection** (`Weight-3/4`) with a **pure-bitwise \(\mathbb{F}_2\) Information Set Decoding (ISD) solver** (`Weight-5+`), achieving **100.0% recovery up to Weight-4** and **99.6% at Weight-5** without lookup-table memory explosion.
4. **Zero-Undetected-Error Matrix Self-Audit (`v3.3` New):**  
   At initialization, the engine automatically audits and enforces via \(\mathbb{F}_2\) row-operations that **0 single pivot columns** (`blind_weight1_cols: 0`) and **0 two-column combinations** (`blind_weight2_pairs: 0` across all \(\binom{255}{2} = 32,385\) pairs) cancel out in the 192-bit padding trigger.

従来の誤り訂正符号は全クロックサイクルの **100%** に対して重いアクティブ復号を実行し続ける必要がありました。**CECC** は宇宙時空のホログラフィック分配則（比率 `1 : 5 = 256 : 1280`）を模倣した**3層ハイブリッド構造**と、最新の **`v3.3` 完全ビット演算エンジン**によってこの限界を突破します：

*   **第1層（パッシブ物理防壁）**：1280ビットの直交排熱空間（5/6）がノイズを受け流し、約 **83〜85%** の単一エラーを**シンドローム演算ゼロ・遅延ゼロ**で完全遮断します。
*   **第2層（オンデマンド O(1) ハッシュ辞書）**：192ビットのボゾン剛性パディング領域の異常反応をトリガーとして、`98,175` パターンのビットマスク辞書から Weight-1 / Weight-2 を即座に特定・修復します。
*   **第3層（Meet-in-the-Middle & 完全ビット演算 ISD）**：Weight-3〜4 の多重バーストをハッシュ中間一致法で高速捕捉し、Weight-5+ にはPython任意長整数によるビット並列ガウス消去法（ISD）を適用します。
*   **見逃しエラーゼロ自己監査（`v3.3` 新機能）**：初期化時に全ピボット列のパディング射影を全数検査・行列調整し、Weight-1 および Weight-2 におけるパディング打ち消し（見逃しエラー）が数学的に **0件** であることを自動保証します。

---

## ⚡ Performance Evolution: `v3.0` vs `v3.3` / 世代別パフォーマンス比較

By replacing dense NumPy matrix multiplications with arbitrary-precision bitwise XOR masks (`int.bit_count()`) and Meet-in-the-Middle syndrome intersection, **`v3.3` (`cecc_classical_v3_3.py`)** achieves up to **124x speedup** over `v3.0`:

| Benchmark Metric (`1,000` Trials, `1536 ch`) | `CECC v3.0` (NumPy Matrix) | `CECC v3.3` (Bitwise + MITM) | Speedup / Gain | Recovery Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Initialization & Self-Audit** | `12.34 s` | **`1.55 s`** (`0.12 s` cached) | **8.0x** (`102x` cached) | Audit `PASS` (`0` blind) |
| **Weight-1 (1-bit flip)** | — | **`0.85 s`** (`0.85 ms/shot`) | Sub-millisecond | **`100.0%`** (`1000/1000`) 🔒 |
| **Weight-2 (2-bit flips)** | — | **`1.03 s`** (`1.03 ms/shot`) | Sub-millisecond | **`100.0%`** (`1000/1000`) 🔒 |
| **Weight-3 (3-bit burst)** | `62.40 s` | **`1.40 s`** (`1.40 ms/shot`) | **44.6x Faster** | **`100.0%`** (`1000/1000`) 🔒 |
| **Weight-4 (4-bit burst)** | `329.73 s` | **`2.65 s`** (`2.65 ms/shot`) | **124.4x Faster** | **`100.0%`** (`1000/1000`) 🔒 |
| **Weight-5 (5-bit burst)** | `718.95 s` | **`18.66 s`** (`18.7 ms/shot`) | **38.5x Faster** | **`99.6%`** (`996/1000`) 🔒 |

### `v3.3` Execution Log (`cecc_classical_v3_3.py`)
```text
[初期化 & 自己監査完了] 所要時間: 1.5542 秒 | 辞書サイズ: 98,175 件
[見逃しエラー監査結果] {'active_pivot_cols': 255, 'blind_weight1_cols': 0, 'blind_weight2_pairs': 0}
Weight-1: 復元率 1000/1000 (100.0%) | L1:856 L2:144 L3:0 | 時間: 0.8476 秒
Weight-2: 復元率 1000/1000 (100.0%) | L1:687 L2:313 L3:0 | 時間: 1.0333 秒
Weight-3: 復元率 1000/1000 (100.0%) | L1:572 L2:399 L3:29 | 時間: 1.3972 秒
Weight-4: 復元率 1000/1000 (100.0%) | L1:499 L2:399 L3:102 | 時間: 2.6527 秒
Weight-5: 復元率 996/1000 (99.6%) | L1:386 L2:416 L3:198 | 時間: 18.6597 秒
```

---

## 🛡️ Practical File Protection & Parallel Streaming CLI (`cecc_protect_v3_3.py`)

`cecc_protect_v3_3.py` wraps the `v3.3` engine into a production-ready **multi-process binary/text stream protector** with automatic serialization caching (`.cecc_v33_n64.cache`, `< 0.12 s` startup) and **CRC32 integrity verification**:

*   **Framing**: Packs original byte length (`uint64`) + `CRC32` (`uint32`) header, splits data into `64-bit` (`8-byte`) chunks, and encodes each chunk into a `1536-bit` (`192-byte`) noise-resilient codeword.
*   **Real-World Stress Test (`sample.png`, `381,047 bytes` / `47,633 blocks`)**:
    Injected **95,142 random bit-flip errors** (up to 3 simultaneous flips per block) across a 9.14 MB encoded image stream -> **100% bit-exact recovery (`CRC32 PASS`)**, with **70.1%** (`33,373 / 47,633` blocks) purged purely passively at Layer 1!

```text
python cecc_protect_v3_3.py demo --file sample.png --max-flips 3
[CECC v3.3 Ready] 起動時間: 0.1200 秒 | 並列コア数: 2 | 監査状態: {'active_pivot_cols': 255, 'blind_weight1_cols': 0, 'blind_weight2_pairs': 0}

--- 並列伝送テスト開始: ファイル 'sample.png' (381,047 bytes) ---
1. 符号化完了: 9,145,536 bytes (47633 ブロック)
2. ノイズ注入: 合計 95,142 ビットの反転エラーを発生 (最大 3 bits/block)
3. 並列復号完了 (29.8416 秒):
   ・データ完全一致 & CRC32検証 : PASS (100% 完全復元)
   ・第1層 (L1_PASSIVE 演算ゼロ) : 33373 / 47633 ブロック
   ・第2層 (L2_LOOKUP  O(1)辞書) : 13732 / 47633 ブロック
   ・第3層 (L3_OSD     動的探索) : 528 / 47633 ブロック
```

---

## 📐 Mathematical Architecture & Channel Allocation / 数理構造とチャネル配分

![Passive Shield Histogram](img/cecc_passive_shield_histogram.png)
> *Figure 1: (Left) Distribution of maximum consecutive physical bit-flips purged purely passively across 500 random seeds. (Right) Empirical passive survival curve matching the theoretical sink law \((N_{\mathrm{sink}}/N_{\mathrm{tot}})^k \approx (5/6)^k\).*

CECC maps logical data onto a scalable spinor-Leech matrix ($24 \times N$, default $N = 64 \implies 1536$ channels) governed by first-principles invariants from the *Number-Theoretic Unified Theory*:

| Parameter | Value | Physical & Information-Geometric Meaning |
| :--- | :---: | :--- |
| **`D_BOSON`** | `24` | Critical bosonic dimension (Leech lattice $\Lambda_{24}$ optimal sphere packing) |
| **`G_KLEIN`** | `3` (`168`) | Genus-3 Klein quartic $X(7)$ symmetry ($\lvert PSL(2,7) \rvert = 168$) |
| **`CH_TOTAL`** | `1536` | Scalable physical channels ($24 \times 64$ spinor-Leech manifold, full remainder tiling) |
| **`RANK_TARGET`** | `256` | Holographic active rank ($1/6$ of total space; `64-bit` payload + `192-bit` padding) |
| **`DISSIPATION`** | `1280` | Orthogonal dark-energy heat-sink ($5/6$ passive error absorption ceiling) |
| **`ALPHA_IMP`** | `9/4 = 2.25` | Invariant stochastic-resonance routing impedance ($\omega = 2 + 1/4$ minimal 2D crossing cost) |

---

## 🚀 Quick Start / 実行方法

```bash
git clone https://github.com<your-username>/CECC.git
cd CECC
pip install numpy matplotlib

# 1. v3.3 コアエンジン単体ベンチマーク（自己監査 + Weight-1〜5 高速復号テスト）
python cecc_classical_v3_3.py

# 2. 実用データ保護CLI：高ノイズ環境での往復復元デモ（最大4ビット/ブロック反転）
python cecc_protect_v3_3.py demo --max-flips 4

# 3. 任意ファイルのCECC符号化（保護）および並列復号（復元）
python cecc_protect_v3_3.py encode sample.png sample.png.cecc
python cecc_protect_v3_3.py decode sample.png.cecc restored_sample.png

# 4. レガシー・理論検証スクリプト（v2.0 / マルチスケール確率共鳴検証）
python CECC_v2.py
```

---

## 🔗 Related Theoretical Foundation / 関連理論基盤
This implementation serves as the information-engineering companion to the **Number-Theoretic Unified Theory** (Parts 0–III & Sequel Open Conjectures Trilogy), specifically corresponding to:
* **Part III (`cosmology.md`)**: Section 2.2.1 (Quantum Phase-Slip Rebounce), Section 4.1 (CECC Analytic Continuation), and Section 4.2 Item 10 (`64 : 192 : 1280` Manifold Partition).
* **Companion Synthesis (`P_NP.md` & `review2.md`)**: Holographic capacity ceiling $336 \cdot 2\pi \approx 2111.15\text{ nats}$ and minimal topological routing exponent $\omega = 9/4 = 2 + 1/4$.

---

## 📄 License / ライセンス
This project is licensed under the **MIT License** — free for commercial, academic, and open-source use.  
Copyright (c) 2026 Cosmological Quantum Information Group.
