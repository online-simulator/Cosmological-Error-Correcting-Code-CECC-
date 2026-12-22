import argparse
import re
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 理論 LER 上下限モデル（CECC.md 付録 A.2 / A.3 準拠）
# ==============================================================================
KAPPA_ADELIC = 2.60799810
P_TH_THEORY = 0.0046  # 回路レベルしきい値 0.46%

def theoretical_ler_bounds(p_arr: np.ndarray, L: int, d_est: int, k: int = 4, R: int = 3):
    """
    回路レベル有効距離 d_circ >= floor(d_est / 2) + 1 に基づく
    LER 理論下限 (%) と 理論上限 (%) を計算する。
    """
    d_circ = (d_est // 2) + 1
    t_eff = (d_circ + 1) // 2
    p_eff = 8.4 * p_arr
    v_cell = 48.0

    # 理論下限（局所時空セルの最小未検出鎖）
    p_cell_fail = np.clip((p_eff ** t_eff) * ((1.0 - p_eff) ** max(1.0, v_cell - t_eff)), 0.0, 0.99)
    ler_lower = (1.0 - (1.0 - p_cell_fail) ** (k * R)) * 100.0

    # 理論上限（アデール情報剛性・パーコレーション上界）
    c_cecc = 0.045
    raw_upper = c_cecc * (k * (L / 48.0) * R) * ((p_arr / P_TH_THEORY) ** t_eff)
    max_uncorr = 1.0 - (2.0 ** (-k))
    ler_upper = np.minimum(max_uncorr, raw_upper) * 100.0

    return ler_lower, ler_upper

# ==============================================================================
# 2. v7.1 ログパーサー
# ==============================================================================
def parse_v71_log(filepath: str) -> list[dict]:
    header_re = re.compile(
        r"\[\[(\d+),\s*(\d+),\s*(\d+)\]\]\s*\(L=(\d+),\s*(\d+)R,\s*Basis\s*([ZX]),\s*([\d,]+)\s*shots,\s*OSD-(\d+)\)"
    )
    row_re = re.compile(
        r"\[v7\.1 Numba\]\s*p=\s*([\d.]+)%\s*\|\s*保持:\s*([\d,]+)/([\d,]+)\s*\(LER:\s*([\d.]+)%\)\s*\|\s*時間:\s*([\d.]+)s\s*\(\s*([\d,]+)\s*shots/s\)\s*\|\s*\[CLEAN:(\d+)\s*辞書:(\d+)\s*BP:(\d+)\s*OSD:(\d+)\s*停滞OSD:(\d+)\]"
    )

    records = []
    cur_meta = None

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m_h = header_re.search(line)
            if m_h:
                cur_meta = {
                    "n": int(m_h.group(1)),
                    "k": int(m_h.group(2)),
                    "d_est": int(m_h.group(3)),
                    "L": int(m_h.group(4)),
                    "rounds": int(m_h.group(5)),
                    "basis": m_h.group(6),
                    "shots": int(m_h.group(7).replace(",", "")),
                    "osd_order": int(m_h.group(8)),
                }
                continue

            m_r = row_re.search(line)
            if m_r and cur_meta is not None:
                rec = dict(cur_meta)
                rec.update({
                    "p_pct": float(m_r.group(1)),
                    "p": float(m_r.group(1)) / 100.0,
                    "retained": int(m_r.group(2).replace(",", "")),
                    "shots": int(m_r.group(3).replace(",", "")),
                    "ler_pct": float(m_r.group(4)),
                    "time_s": float(m_r.group(5)),
                    "shots_per_s": float(m_r.group(6).replace(",", "")),
                    "CLEAN": int(m_r.group(7)),
                    "LOOKUP": int(m_r.group(8)),
                    "BP": int(m_r.group(9)),
                    "OSD": int(m_r.group(10)),
                    "OSD_STALL": int(m_r.group(11)),
                })
                records.append(rec)

    return records

# ==============================================================================
# 3. 集計表示 & 4パネル可視化
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="CECC v7.1 ベンチマークログ集計・可視化ツール")
    parser.add_argument("--log", required=True, help="v7.1 出力テキストファイルのパス")
    parser.add_argument("--out-img", default="cecc_v71_benchmark_summary.png", help="出力グラフ画像パス")
    args = parser.parse_args()

    records = parse_v71_log(args.log)
    if not records:
        print("エラー: ログから有効な v7.1 レコードを抽出できませんでした。")
        return

    print(f"抽出レコード数: {len(records)} 件\n")

    # グラフスタイル設定（論文シリーズ統一ダークテーマ）
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#9ca3af")

    lifts = sorted(list(set(r["L"] for r in records)))
    colors = plt.cm.plasma(np.linspace(0.15, 0.92, max(len(lifts), 2)))

    # --------------------------------------------------------------------------
    # Panel 1: 物理エラー率 p vs 論理エラー率 LER（しきい値交差 & 理論上下限）
    # --------------------------------------------------------------------------
    ax1 = axes[0, 0]
    for idx, L_val in enumerate(lifts):
        sub = sorted([r for r in records if r["L"] == L_val and r["basis"] == "X"], key=lambda x: x["p_pct"])
        if not sub:
            sub = sorted([r for r in records if r["L"] == L_val], key=lambda x: x["p_pct"])
        if not sub:
            continue
        p_vals = np.array([r["p_pct"] for r in sub])
        # 0.000% は対数プロット用に 1/(2*shots)*100 の下限フロアでプロット
        ler_plot = np.array([max(r["ler_pct"], 50.0 / r["shots"]) for r in sub])
        d_est = sub[0]["d_est"]
        n_q = sub[0]["n"]
        ax1.plot(
            p_vals, ler_plot, marker="o", linewidth=2.2, color=colors[idx],
            label=f"L={L_val} [[{n_q},4,{d_est}]]"
        )

    # 理論上下限バンドの描画（最大 L 基準）
    max_L = max(lifts)
    max_d = max(r["d_est"] for r in records if r["L"] == max_L)
    p_grid = np.linspace(0.001, 0.006, 100)
    low_b, up_b = theoretical_ler_bounds(p_grid, max_L, max_d)
    ax1.fill_between(
        p_grid * 100.0, np.maximum(low_b, 0.025), np.maximum(up_b, 0.025),
        color="#38bdf8", alpha=0.14, label=f"Theoretical LER Band (L={max_L})"
    )
    ax1.axvline(P_TH_THEORY * 100.0, color="#f43f5e", linestyle=":", linewidth=2.0, label="Circuit Threshold $p_{th} \\approx 0.46\\%$")
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 20.0)
    ax1.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=11)
    ax1.set_ylabel("Logical Error Rate LER (%) [Log Scale]", fontsize=11)
    ax1.set_title("(a) Circuit-Level LER vs Physical Noise p & Threshold Crossing", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5, ncol=2)

    # --------------------------------------------------------------------------
    # Panel 2: リフト周期 L vs LER スケーリング（ノイズ率 p ごとの推移）
    # --------------------------------------------------------------------------
    ax2 = axes[0, 1]
    p_targets = sorted(list(set(r["p_pct"] for r in records)))
    p_colors = plt.cm.viridis(np.linspace(0.2, 0.95, max(len(p_targets), 2)))
    for idx, p_t in enumerate(p_targets):
        sub = sorted([r for r in records if abs(r["p_pct"] - p_t) < 1e-4], key=lambda x: x["L"])
        if len(sub) < 2:
            continue
        ls = [r["L"] for r in sub]
        lers = [r["ler_pct"] for r in sub]
        ax2.plot(ls, lers, marker="s", linewidth=2.0, color=p_colors[idx], label=f"p = {p_t:.2f}%")

    ax2.set_xlabel("Klein Lift Size L (Total Qubits = 6L)", fontsize=11)
    ax2.set_ylabel("Logical Error Rate LER (%)", fontsize=11)
    ax2.set_title("(b) LER Scaling across Lift Period L", fontsize=12, fontweight="bold")
    ax2.legend(loc="best", fontsize=9)

    # --------------------------------------------------------------------------
    # Panel 3: 4層ハイブリッド復号の解決内訳（BP vs OSD-1 比率）
    # --------------------------------------------------------------------------
    ax3 = axes[1, 0]
    sub_max = sorted([r for r in records if r["L"] == max_L], key=lambda x: x["p_pct"])
    if sub_max:
        x_labels = [f"{r['p_pct']:.2f}%" for r in sub_max]
        shots_arr = np.array([r["shots"] for r in sub_max], dtype=float)
        fast_pct = np.array([r["CLEAN"] + r["LOOKUP"] + r["BP"] for r in sub_max]) / shots_arr * 100.0
        osd_pct = np.array([r["OSD"] for r in sub_max]) / shots_arr * 100.0
        stall_pct = np.array([r["OSD_STALL"] for r in sub_max]) / shots_arr * 100.0

        x_pos = np.arange(len(x_labels))
        ax3.bar(x_pos, fast_pct, color="#10b981", label="Fast Path (CLEAN + Lookup + BP)")
        ax3.bar(x_pos, osd_pct, bottom=fast_pct, color="#3b82f6", label="Full-Iter OSD-1")
        ax3.bar(x_pos, stall_pct, bottom=fast_pct + osd_pct, color="#f59e0b", label="Dynamic Stall OSD-1")
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(x_labels)
        ax3.set_ylim(0, 105)
        ax3.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=11)
        ax3.set_ylabel("Shot Resolution Share (%)", fontsize=11)
        ax3.set_title(f"(c) 4-Layer Decoder Resolution Breakdown (L={max_L})", fontsize=12, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=9)

    # --------------------------------------------------------------------------
    # Panel 4: Numba LLVM JIT スループット（shots/s）
    # --------------------------------------------------------------------------
    ax4 = axes[1, 1]
    for idx, L_val in enumerate(lifts):
        sub = sorted([r for r in records if r["L"] == L_val], key=lambda x: x["p_pct"])
        if not sub:
            continue
        p_vals = [r["p_pct"] for r in sub]
        sps_vals = [r["shots_per_s"] for r in sub]
        ax4.plot(p_vals, sps_vals, marker="^", linewidth=2.0, color=colors[idx], label=f"L={L_val}")

    ax4.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=11)
    ax4.set_ylabel("Throughput (shots / sec)", fontsize=11)
    ax4.set_title("(d) Numba LLVM Parallel Decoder Throughput", fontsize=12, fontweight="bold")
    ax4.legend(loc="best", fontsize=8.5, ncol=2)

    plt.tight_layout()
    plt.savefig(args.out_img, dpi=200)
    print(f"グラフを '{args.out_img}' に保存しました。")

if __name__ == "__main__":
    main()
