import argparse
import csv
import glob
import os
import re
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 統一マスター方程式（master.md）に基づく第一原理定数 & 一般化上下界
# ==============================================================================
PI = np.pi
E = np.e
LN2 = np.log(2.0)
ZPE = 0.57993769
DELTA_ZPE = 0.00272203
DS0 = -0.83667323
V_KLEIN = np.log(168.0 + 2.0 * PI)

P_TH_1ST = (DELTA_ZPE / LN2) * (PI / 2.0)             # ~ 0.006169 (0.617%)
C_1ST = (2.0 * (1.0 + DS0)) / V_KLEIN                  # ~ 0.06330
R0_BASE = 3.0                                          # 基準時間セル（クライン種数 g=3）

def generalized_first_principles_bounds(p_arr: np.ndarray, L: int, R: int = 3, k: int = 4):
    """
    ラウンド数 R と飽和キャップ 15/16 を明示した一般化・第一原理サンドイッチ則
    """
    d_opt = np.maximum(2.0, (6.0 / 14.0) * L)
    d_worst = np.maximum(2.0, 0.5 * L * (ZPE / LN2))

    ratio_p = np.maximum(p_arr / P_TH_1ST, 0.0)
    r_scale = R / R0_BASE

    # 一般化理論下界
    lam_low = C_1ST * L * r_scale * (ratio_p ** ((d_opt + 1.0) / 2.0))
    ler_lower = (1.0 - np.exp(-np.clip(lam_low, 0.0, 500.0))) * 100.0

    # 一般化理論上界 + 時間境界フロア補正 + 熱化キャップ (1 - 2^-k)
    lam_floor = R * ((1.0 + DS0) ** 2) * (L / 168.0) * (ratio_p ** 2.0)
    lam_up = (L / LN2) * r_scale * (ratio_p ** ((d_worst + 1.0) / 2.0)) + lam_floor
    raw_upper = 1.0 - np.exp(-np.clip(lam_up, 0.0, 500.0))
    thermal_cap = 1.0 - (2.0 ** (-k))
    ler_upper = np.minimum(thermal_cap, raw_upper) * 100.0

    return ler_lower, ler_upper

# ==============================================================================
# 2. 統合データローダー（.txt ログ & .csv 途中ファイル自動対応）
# ==============================================================================
def load_all_v71_data(paths: list[str]) -> list[dict]:
    # Windows PowerShell / cmd 対策: ワイルドカード文字列を glob で展開する
    expanded_paths: list[str] = []
    for p in paths:
        matches = glob.glob(p)
        if matches:
            expanded_paths.extend(sorted(matches))
        else:
            expanded_paths.append(p)

    header_re = re.compile(
        r"\[\[(\d+),\s*(\d+),\s*(\d+)\]\]\s*\(L=(\d+),\s*(\d+)R,\s*Basis\s*([ZX]),\s*([\d,]+)\s*shots,\s*OSD-(\d+)\)"
    )
    row_re = re.compile(
        r"\[v7\.1 Numba\]\s*p=\s*([\d.]+)%\s*\|\s*保持:\s*([\d,]+)/([\d,]+)\s*\(LER:\s*([\d.]+)%\)\s*\|\s*時間:\s*([\d.]+)s\s*\(\s*([\d,]+)\s*shots/s\)\s*\|\s*\[CLEAN:(\d+)\s*辞書:(\d+)\s*BP:(\d+)\s*OSD:(\d+)\s*停滞OSD:(\d+)\]"
    )

    dedup: dict[tuple, dict] = {}

    for path in expanded_paths:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue

        fname = os.path.basename(path).lower()
        # ファイル名からのフォールバックメタ情報推定 (例: o1r6_2.csv -> osd=1, rounds=6)
        inferred_osd = 0 if "o0" in fname else 1
        m_rnd = re.search(r"r(\d+)", fname)
        inferred_rounds = int(m_rnd.group(1)) if m_rnd else 3

        if path.lower().endswith(".csv"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        rec = {
                            "L": int(row["L"]),
                            "n": int(row["n"]),
                            "k": int(row["k"]),
                            "d_est": int(row["d_est"]),
                            "basis": row["basis"].strip(),
                            "p_pct": round(float(row["p_pct"]), 4),
                            "shots": int(row["shots"]),
                            "retained": int(row["retained"]),
                            "ler_pct": float(row["ler_pct"]),
                            "time_s": float(row["time_s"]),
                            "shots_per_s": float(row["shots_per_s"]),
                            "CLEAN": int(row["CLEAN"]),
                            "LOOKUP": int(row["LOOKUP"]),
                            "BP": int(row["BP"]),
                            "OSD": int(row["OSD"]),
                            "OSD_STALL": int(row["OSD_STALL"]),
                            "rounds": inferred_rounds,
                            "osd_order": inferred_osd,
                        }
                        key = (rec["rounds"], rec["osd_order"], rec["L"], rec["basis"], rec["p_pct"])
                        dedup[key] = rec
                    except (KeyError, ValueError):
                        continue
        else:
            cur_meta = None
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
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
                            "p_pct": round(float(m_r.group(1)), 4),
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
                        key = (rec["rounds"], rec["osd_order"], rec["L"], rec["basis"], rec["p_pct"])
                        dedup[key] = rec

    return list(dedup.values())

# ==============================================================================
# 3. 図版 A：第7章用「抜粋 4パネル統合図」（代表スケール・しきい値・R比較・OSD比較）
# ==============================================================================
def plot_chapter7_summary(records: list[dict], out_path: str):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=220)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#9ca3af")

    # --- (a) R=3, OSD-1 しきい値交差 & 第一原理サンドイッチ包絡線 (L=27..243) ---
    ax1 = axes[0, 0]
    hl_lifts = [27, 51, 99, 147, 171, 219, 243]
    colors = plt.cm.plasma(np.linspace(0.15, 0.92, len(hl_lifts)))
    for idx, L_val in enumerate(hl_lifts):
        sub = sorted(
            [r for r in records if r["rounds"] == 3 and r["osd_order"] == 1 and r["L"] == L_val and r["basis"] == "Z" and r["p_pct"] > 0],
            key=lambda x: x["p_pct"]
        )
        if not sub:
            continue
        p_vals = [r["p_pct"] for r in sub]
        lers = [max(r["ler_pct"], 0.025) for r in sub]
        ax1.plot(p_vals, lers, marker="o", markersize=5, lw=2.1, color=colors[idx],
                 label=f"L={L_val} [[{sub[0]['n']},4,{sub[0]['d_est']}]]")

    p_grid = np.linspace(0.001, 0.010, 150)
    low_b, up_b = generalized_first_principles_bounds(p_grid, L=168, R=3)
    ax1.fill_between(p_grid * 100.0, np.maximum(low_b, 0.025), np.maximum(up_b, 0.025),
                     color="#38bdf8", alpha=0.14, label="1st-Principles Band (L=168, R=3)")
    ax1.axvline(P_TH_1ST * 100.0, color="#f43f5e", linestyle=":", lw=2.2, label=r"$p_{\mathrm{th}}^{\mathrm{1st}} \approx 0.617\%$")
    ax1.axhline(93.75, color="#fbbf24", linestyle="--", lw=1.4, label="Thermal Limit 15/16 (93.75%)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 110.0)
    ax1.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=10.5)
    ax1.set_ylabel("Logical Error Rate LER (%) [Log]", fontsize=10.5)
    ax1.set_title("(a) Threshold Crossing & First-Principles Bounds (R=3, OSD-1)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.8, ncol=2, framealpha=0.88)

    # --- (b) ラウンド数比較 (R=1 vs R=3 vs R=6, L=168/171 基準) ---
    ax2 = axes[0, 1]
    round_configs = [
        (1, 171, "#10b981", "o", "R=1 (L=171 [[342,4,80]])"),
        (3, 168, "#3b82f6", "s", "R=3 (L=168 [[336,4,80]])"),
        (6, 168, "#f59e0b", "^", "R=6 (L=168 [[336,4,80]])"),
    ]
    for rnd, l_t, col, mk, lbl in round_configs:
        sub = sorted(
            [r for r in records if r["rounds"] == rnd and r["osd_order"] == 1 and r["L"] == l_t and r["basis"] == "Z" and r["p_pct"] > 0],
            key=lambda x: x["p_pct"]
        )
        if sub:
            ax2.plot([r["p_pct"] for r in sub], [max(r["ler_pct"], 0.025) for r in sub],
                     marker=mk, markersize=6, lw=2.3, color=col, label=lbl)
            # 対応する理論上界を破線で重ね描き
            pg = np.linspace(0.001, 0.010, 100)
            _, ub = generalized_first_principles_bounds(pg, L=l_t, R=rnd)
            ax2.plot(pg * 100.0, np.maximum(ub, 0.025), linestyle="--", lw=1.2, color=col, alpha=0.65)

    ax2.axhline(93.75, color="#fbbf24", linestyle=":", lw=1.4, label="Thermal Limit 15/16 (93.75%)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.02, 110.0)
    ax2.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=10.5)
    ax2.set_ylabel("Logical Error Rate LER (%) [Log]", fontsize=10.5)
    ax2.set_title("(b) Temporal Scaling Across Rounds R=1, 3, 6 (Solid: Empirical, Dashed: Upper)", fontsize=11.2, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.88)

    # --- (c) OSD-0 vs OSD-1 精度向上比較 (R=3 & R=6, 中小スケール) ---
    ax3 = axes[1, 0]
    osd_pairs = [
        (3, 24, "X", "#38bdf8", "R=3, L=24 (Basis X)"),
        (3, 48, "X", "#818cf8", "R=3, L=48 (Basis X)"),
        (6, 24, "X", "#34d399", "R=6, L=24 (Basis X)"),
        (6, 48, "X", "#fbbf24", "R=6, L=48 (Basis X)"),
    ]
    for rnd, l_t, bs, col, lbl in osd_pairs:
        s0 = sorted(
            [r for r in records if r["rounds"] == rnd and r["osd_order"] == 0 and r["L"] == l_t and r["basis"] == bs],
            key=lambda x: x["p_pct"],
        )
        s1 = sorted(
            [r for r in records if r["rounds"] == rnd and r["osd_order"] == 1 and r["L"] == l_t and r["basis"] == bs],
            key=lambda x: x["p_pct"],
        )
        if s0 and s1:
            ax3.plot(
                [r["p_pct"] for r in s0],
                [r["ler_pct"] for r in s0],
                linestyle="--",
                marker="x",
                lw=1.5,
                color=col,
                alpha=0.75,
                label=f"{lbl} [OSD-0]",
            )
            ax3.plot(
                [r["p_pct"] for r in s1],
                [r["ler_pct"] for r in s1],
                linestyle="-",
                marker="o",
                lw=2.2,
                color=col,
                label=f"{lbl} [OSD-1]",
            )

    ax3.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=10.5)
    ax3.set_ylabel("Logical Error Rate LER (%)", fontsize=10.5)
    ax3.set_title("(c) Sub-Threshold LER Reduction: OSD-0 (Dashed) vs. OSD-1 (Solid)", fontsize=11.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.88)

    # --- (d) 超臨界極限における 15/16 (93.75%) 熱化プラトー収束 (R=1, p=0.6%..3.0%) ---
    ax4 = axes[1, 1]
    ultra_lifts = [27, 51, 99, 147, 171, 219, 243]
    u_cols = plt.cm.viridis(np.linspace(0.15, 0.95, len(ultra_lifts)))
    for idx, L_val in enumerate(ultra_lifts):
        sub = sorted(
            [r for r in records if r["rounds"] == 1 and r["osd_order"] == 1 and r["L"] == L_val and r["basis"] == "Z" and r["p_pct"] >= 0.6],
            key=lambda x: x["p_pct"],
        )
        if sub:
            ax4.plot(
                [r["p_pct"] for r in sub],
                [r["ler_pct"] for r in sub],
                marker="s",
                markersize=5,
                lw=2.0,
                color=u_cols[idx],
                label=f"L={L_val} [[{sub[0]['n']},4,{sub[0]['d_est']}]]",
            )

    ax4.axhline(93.75, color="#f43f5e", linestyle="--", lw=2.2, label=r"Theoretical Thermal Cap $1 - 2^{-4} = 15/16$ (93.75%)")
    ax4.set_ylim(0, 103)
    ax4.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=10.5)
    ax4.set_ylabel("Logical Error Rate LER (%)", fontsize=10.5)
    ax4.set_title("(d) Super-Threshold Saturation to 15/16 (93.75%) Thermal Limit (R=1)", fontsize=11.5, fontweight="bold")
    ax4.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.88)

    plt.tight_layout(pad=2.0)
    plt.savefig(out_path, dpi=220)
    print(f"[第7章 抜粋図版] を '{out_path}' に保存しました。")


# ==============================================================================
# 4. 図版 B：付録用「網羅 6パネル解析図」（全スケール・Z/X双対・層内訳・スループット）
# ==============================================================================
def plot_appendix_comprehensive(records: list[dict], out_path: str):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 2, figsize=(17.0, 16.0), dpi=220)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#9ca3af")

    # (1) R=3, OSD-1 全スケール L=3..243 (Basis X) + サンドイッチ上下限
    ax1 = axes[0, 0]
    lifts_r3 = sorted(list(set(r["L"] for r in records if r["rounds"] == 3 and r["osd_order"] == 1)))
    hl_r3 = [12, 24, 48, 72, 96, 120, 144, 168, 192, 219, 243]
    hl_r3 = [L for L in hl_r3 if L in lifts_r3]
    cols_r3 = plt.cm.plasma(np.linspace(0.15, 0.95, max(len(hl_r3), 2)))

    for L_val in lifts_r3:
        sub = sorted(
            [r for r in records if r["rounds"] == 3 and r["osd_order"] == 1 and r["L"] == L_val and r["basis"] == "X" and r["p_pct"] > 0],
            key=lambda x: x["p_pct"],
        )
        if not sub:
            continue
        p_v = [r["p_pct"] for r in sub]
        l_v = [max(r["ler_pct"], 0.025) for r in sub]
        if L_val in hl_r3:
            ax1.plot(p_v, l_v, marker="o", markersize=4.5, lw=2.0, color=cols_r3[hl_r3.index(L_val)], label=f"L={L_val}")
        else:
            ax1.plot(p_v, l_v, lw=0.8, color="#64748b", alpha=0.35)

    pg = np.linspace(0.001, 0.010, 120)
    lb, ub = generalized_first_principles_bounds(pg, L=204, R=3)
    ax1.fill_between(pg * 100.0, np.maximum(lb, 0.025), np.maximum(ub, 0.025), color="#38bdf8", alpha=0.14, label="1st-Principles Band (L=204, R=3)")
    ax1.axvline(P_TH_1ST * 100.0, color="#f43f5e", linestyle=":", lw=2.0, label=r"$p_{th}^{1st} \approx 0.617\%$")
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 105.0)
    ax1.set_title("(1) Comprehensive R=3 Sweep (L=3..243, Basis X, OSD-1)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Physical Circuit Error Rate p (%)")
    ax1.set_ylabel("LER (%) [Log]")
    ax1.legend(loc="lower right", fontsize=7.5, ncol=3)

    # (2) R=6, OSD-1 全スケール L=3..204 (Basis X) + サンドイッチ上下限
    ax2 = axes[0, 1]
    lifts_r6 = sorted(list(set(r["L"] for r in records if r["rounds"] == 6 and r["osd_order"] == 1)))
    hl_r6 = [12, 24, 48, 72, 96, 120, 144, 156, 168, 192, 204]
    hl_r6 = [L for L in hl_r6 if L in lifts_r6]
    cols_r6 = plt.cm.plasma(np.linspace(0.15, 0.95, max(len(hl_r6), 2)))

    for L_val in lifts_r6:
        sub = sorted(
            [r for r in records if r["rounds"] == 6 and r["osd_order"] == 1 and r["L"] == L_val and r["basis"] == "X" and r["p_pct"] > 0],
            key=lambda x: x["p_pct"],
        )
        if not sub:
            continue
        p_v = [r["p_pct"] for r in sub]
        l_v = [max(r["ler_pct"], 0.025) for r in sub]
        if L_val in hl_r6:
            ax2.plot(p_v, l_v, marker="s", markersize=4.5, lw=2.0, color=cols_r6[hl_r6.index(L_val)], label=f"L={L_val}")
        else:
            ax2.plot(p_v, l_v, lw=0.8, color="#64748b", alpha=0.35)

    pg6 = np.linspace(0.001, 0.006, 120)
    lb6, ub6 = generalized_first_principles_bounds(pg6, L=204, R=6)
    ax2.fill_between(pg6 * 100.0, np.maximum(lb6, 0.025), np.maximum(ub6, 0.025), color="#f59e0b", alpha=0.14, label="1st-Principles Band (L=204, R=6)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.02, 105.0)
    ax2.set_title("(2) Comprehensive R=6 Sweep (L=3..204, Basis X, OSD-1)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Physical Circuit Error Rate p (%)")
    ax2.set_ylabel("LER (%) [Log]")
    ax2.legend(loc="lower right", fontsize=7.5, ncol=3)

    # (3) 双対対称性スケーリング: R=3 L vs LER (Basis X 実線 / Basis Z 破線)
    ax3 = axes[1, 0]
    p_list_3 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    p_cols = plt.cm.viridis(np.linspace(0.18, 0.95, len(p_list_3)))
    for idx, pt in enumerate(p_list_3):
        sx = sorted(
            [r for r in records if r["rounds"] == 3 and r["osd_order"] == 1 and abs(r["p_pct"] - pt) < 1e-4 and r["basis"] == "X"],
            key=lambda x: x["L"],
        )
        sz = sorted(
            [r for r in records if r["rounds"] == 3 and r["osd_order"] == 1 and abs(r["p_pct"] - pt) < 1e-4 and r["basis"] == "Z"],
            key=lambda x: x["L"],
        )
        if sx:
            ax3.plot([r["L"] for r in sx], [r["ler_pct"] for r in sx], marker="o", markersize=3.5, lw=1.9, color=p_cols[idx], label=f"p={pt:.2f}% (X)")
        if sz:
            ax3.plot([r["L"] for r in sz], [r["ler_pct"] for r in sz], linestyle="--", lw=1.2, alpha=0.75, color=p_cols[idx], label=f"p={pt:.2f}% (Z)")
    ax3.set_ylim(-1.5, 42.0)
    ax3.set_title("(3) Dual-Basis Symmetry Scaling across L (R=3, OSD-1)", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("Klein Lift Size L (Total Qubits = 6L)")
    ax3.set_ylabel("LER (%)")
    ax3.legend(loc="upper right", fontsize=7.5, ncol=2)

    # (4) 双対対称性スケーリング: R=6 L vs LER (Basis X 実線 / Basis Z 破線)
    ax4 = axes[1, 1]
    for idx, pt in enumerate(p_list_3):
        sx = sorted(
            [r for r in records if r["rounds"] == 6 and r["osd_order"] == 1 and abs(r["p_pct"] - pt) < 1e-4 and r["basis"] == "X"],
            key=lambda x: x["L"],
        )
        sz = sorted(
            [r for r in records if r["rounds"] == 6 and r["osd_order"] == 1 and abs(r["p_pct"] - pt) < 1e-4 and r["basis"] == "Z"],
            key=lambda x: x["L"],
        )
        if sx:
            ax4.plot([r["L"] for r in sx], [r["ler_pct"] for r in sx], marker="s", markersize=3.5, lw=1.9, color=p_cols[idx], label=f"p={pt:.2f}% (X)")
        if sz:
            ax4.plot([r["L"] for r in sz], [r["ler_pct"] for r in sz], linestyle="--", lw=1.2, alpha=0.75, color=p_cols[idx], label=f"p={pt:.2f}% (Z)")
    ax4.set_ylim(-1.5, 62.0)
    ax4.set_title("(4) Dual-Basis Symmetry Scaling across L (R=6, OSD-1)", fontsize=11.5, fontweight="bold")
    ax4.set_xlabel("Klein Lift Size L (Total Qubits = 6L)")
    ax4.set_ylabel("LER (%)")
    ax4.legend(loc="upper right", fontsize=7.5, ncol=2)

    # (5) 4層ハイブリッド復号の解決比率 (L=168, R=3, p=0.10%..0.60%)
    ax5 = axes[2, 0]
    sub_b = sorted(
        [r for r in records if r["rounds"] == 3 and r["osd_order"] == 1 and r["L"] == 168 and r["basis"] == "X"],
        key=lambda x: x["p_pct"],
    )
    if sub_b:
        xl = [f"{r['p_pct']:.2f}%" for r in sub_b]
        sh = np.array([r["shots"] for r in sub_b], dtype=float)
        fp = np.array([r["CLEAN"] + r["LOOKUP"] + r["BP"] for r in sub_b]) / sh * 100.0
        op = np.array([r["OSD"] for r in sub_b]) / sh * 100.0
        sp = np.array([r["OSD_STALL"] for r in sub_b]) / sh * 100.0
        xp = np.arange(len(xl))
        ax5.bar(xp, fp, width=0.55, color="#10b981", label="Fast Path (CLEAN + Lookup + BP)")
        ax5.bar(xp, op, width=0.55, bottom=fp, color="#3b82f6", label="Full-Iter OSD-1")
        ax5.bar(xp, sp, width=0.55, bottom=fp + op, color="#f59e0b", label="Dynamic Stall OSD-1")
        ax5.set_xticks(xp)
        ax5.set_xticklabels(xl)
        ax5.set_ylim(0, 108)
        ax5.set_title("(5) 4-Layer Decoder Resolution Share (L=168, R=3, Basis X)", fontsize=11.5, fontweight="bold")
        ax5.set_xlabel("Physical Circuit Error Rate p (%)")
        ax5.set_ylabel("Resolution Share (%)")
        ax5.legend(loc="upper right", fontsize=8.5)

    # (6) Numba LLVM スループット比較 (R=1 vs R=3 vs R=6)
    ax6 = axes[2, 1]
    tp_configs = [
        (1, 243, "X", "#10b981", "R=1, L=243 (1,458 Qubits)"),
        (3, 168, "X", "#3b82f6", "R=3, L=168 (1,008 Qubits)"),
        (3, 48, "X", "#818cf8", "R=3, L=48 (288 Qubits)"),
        (6, 156, "X", "#f59e0b", "R=6, L=156 (936 Qubits)"),
    ]
    for rnd, l_t, bs, col, lbl in tp_configs:
        sub = sorted(
            [r for r in records if r["rounds"] == rnd and r["osd_order"] == 1 and r["L"] == l_t and r["basis"] == bs and r["p_pct"] > 0],
            key=lambda x: x["p_pct"],
        )
        if sub:
            ax6.plot([r["p_pct"] for r in sub], [r["shots_per_s"] for r in sub], marker="^", markersize=5, lw=2.0, color=col, label=lbl)
    ax6.set_yscale("log")
    ax6.set_title("(6) Numba LLVM Parallel Decoder Throughput across Scales & Rounds", fontsize=11.5, fontweight="bold")
    ax6.set_xlabel("Physical Circuit Error Rate p (%)")
    ax6.set_ylabel("Throughput (shots / sec) [Log]")
    ax6.legend(loc="upper right", fontsize=8.2)

    plt.tight_layout(pad=2.0)
    plt.savefig(out_path, dpi=220)
    print(f"[付録 網羅図版] を '{out_path}' に保存しました。")


def main():
    parser = argparse.ArgumentParser(description="CECC v7.1 第7章抜粋版＆付録網羅版グラフ一括生成")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["cecc_stim_bposd_benchmark_v7_1_*.txt", "cecc_stim_bposd_benchmark_v7_1_*.csv"],
        help="全 .txt および .csv ログファイルパス",
    )
    parser.add_argument("--out-ch7", default="cecc_v71_ch7_summary.png")
    parser.add_argument("--out-app", default="cecc_v71_appendix_comprehensive.png")
    args = parser.parse_args()

    records = load_all_v71_data(args.inputs)
    print(f"統合ロード完了: 重複排除後の有効レコード数 = {len(records)} 件")
    if not records:
        return

    plot_chapter7_summary(records, args.out_ch7)
    plot_appendix_comprehensive(records, args.out_app)


if __name__ == "__main__":
    main()

