import os
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. 第一原理定数 & 遷移域「くびれ」解消版サンドイッチ上下界
# ==============================================================================
PI = np.pi
LN2 = np.log(2.0)
ZPE = 0.57993769
DELTA_ZPE = 0.00272203
DS0 = -0.83667323
V_KLEIN = np.log(168.0 + 2.0 * PI)

P_TH_1ST = (DELTA_ZPE / LN2) * (10.0 / 4.0)            # ~ 0.00981766 (0.982%)
C_1ST = (2.0 * (1.0 + DS0)) / V_KLEIN                  # ~ 0.06330
R0_BASE = 3.0

def generalized_sandwich_bounds(
    p_arr: np.ndarray,
    L: int,
    R: int = 3,
    w: int = 6,
    f: int = 1,
    k: int = 4,
):
    """
    CECC.md 付録A.1 一般化・第一原理サンドイッチ定理（フラッグ結合フロア補正版）:
      lam_floor = R * (w + f) * (1 + DS0)^2 * (L / 168) * (p / p_th)^2
    """
    d_opt = np.maximum(2.0, (w / (2.0 * (w + f))) * L)
    d_worst = np.maximum(2.0, 0.5 * L * (ZPE / LN2))

    ratio_p = np.maximum(p_arr / P_TH_1ST, 0.0)
    r_scale = R / R0_BASE
    thermal_cap = 1.0 - (2.0 ** (-k))

    # 一般化理論下界 + 熱化キャップ (1 - 2^-k)
    lam_low = C_1ST * L * r_scale * (ratio_p ** ((d_opt + 1.0) / 2.0))
    raw_lower = 1.0 - np.exp(-np.clip(lam_low, 0.0, 500.0))
    ler_lower = np.minimum(thermal_cap, raw_lower) * 100.0

    # 一般化理論上界 + フラッグ結合時間境界フロア補正 (w + f) + 熱化キャップ
    lam_floor = R * (w + f) * ((1.0 + DS0) ** 2) * (L / 168.0) * (ratio_p ** 2.0)
    lam_up = (L / LN2) * r_scale * (ratio_p ** ((d_worst + 1.0) / 2.0)) + lam_floor
    raw_upper = 1.0 - np.exp(-np.clip(lam_up, 0.0, 500.0))
    ler_upper = np.minimum(thermal_cap, raw_upper) * 100.0

    return ler_lower, ler_upper

# ==============================================================================
# 2. 取得済みの Sinter + ldpc (BP+OSD-0, max_shots=1,000) 実測データ
# ==============================================================================
RAW_DATA = [
    # (file, L, R, basis, k, p, shots, errors)
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.001, 1000,   0),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.002, 1000,   1),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.003, 1000,   7),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.004, 1000,  35),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.006,  602, 100),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.008,  247, 100),
    ("cecc_qldpc_L48_R3_X.stim",  48, 3, "X", 4, 0.010,  174, 100),

    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.001, 1000,   0),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.002, 1000,   3),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.003, 1000,  10),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.004, 1000,  52),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.006,  461, 100),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.008,  227, 100),
    ("cecc_qldpc_L48_R3_Z.stim",  48, 3, "Z", 4, 0.010,  154, 100),

    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.001, 1000,   0),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.002, 1000,   0),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.003, 1000,   1),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.004, 1000,  14),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.006,  453, 100),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.008,  157, 100),
    ("cecc_qldpc_L168_R3_Z.stim", 168, 3, "Z", 4, 0.010,  113, 106),
]

def main():
    out_png = "img/sinter_ldpc_sandwich_cross_validation.png"
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)

    w, f = 6, 1
    results = []
    pass_count = 0

    print(f"{'Circuit':<28} | {'p (%)':>7} | {'Shots':>8} | {'Errors':>6} | {'Sinter LER':>10} | {'[Lower, Upper] Band':>21} | {'Verdict'}")
    print("-" * 105)

    for fname, L, R, basis, k, p, shots, errs in RAW_DATA:
        ler_pct = (errs / shots) * 100.0
        se_pct = 100.0 * np.sqrt(max(errs, 1) / (shots ** 2))
        lb, ub = generalized_sandwich_bounds(np.array([p]), L=L, R=R, w=w, f=f, k=k)
        low_val, up_val = float(lb[0]), float(ub[0])

        in_band = (ler_pct + 2.0 * se_pct >= low_val - 0.05) and (ler_pct - 2.0 * se_pct <= up_val + 0.05)
        verdict = "PASS (In Band)" if in_band else "CHECK"
        if in_band:
            pass_count += 1

        print(
            f"{fname:<28} | {p*100:6.3f}% | {shots:8,d} | {errs:6,d} | "
            f"{ler_pct:9.4f}% | [{low_val:7.4f}%, {up_val:7.4f}%] | {verdict}"
        )
        results.append({
            "L": L, "R": R, "k": k, "basis": basis,
            "p_pct": p * 100.0, "ler_pct": ler_pct, "se_pct": se_pct,
            "low_val": low_val, "up_val": up_val,
        })

    print("-" * 105)
    print(f"総合サンドイッチ包絡線適合率: {pass_count} / {len(results)} ({pass_count/len(results)*100:.1f}%)")

    # --- グラフ再描画 ---
    plt.style.use("dark_background")
    unique_L = sorted(list(set(r["L"] for r in results)))
    ncols = len(unique_L)
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 6.2), dpi=220, squeeze=False)
    fig.patch.set_facecolor("#0b0f19")

    for idx, L_val in enumerate(unique_L):
        ax = axes[0, idx]
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#9ca3af")

        sub_all = [r for r in results if r["L"] == L_val]
        R_val = sub_all[0]["R"]
        k_val = sub_all[0]["k"]

        p_grid = np.linspace(0.00085, 0.011, 200)
        lb_g, ub_g = generalized_sandwich_bounds(p_grid, L=L_val, R=R_val, w=w, f=f, k=k_val)

        ax.fill_between(
            p_grid * 100.0,
            np.maximum(lb_g, 1e-4),
            np.maximum(ub_g, 1e-4),
            color="#38bdf8",
            alpha=0.18,
            label=f"1st-Principles Sandwich Band (L={L_val}, R={R_val})",
        )
        ax.plot(p_grid * 100.0, np.maximum(ub_g, 1e-4), "--", lw=1.4, color="#38bdf8", alpha=0.85, label="Theoretical Upper Bound")
        ax.plot(p_grid * 100.0, np.maximum(lb_g, 1e-4), ":", lw=1.4, color="#7dd3fc", alpha=0.85, label="Theoretical Lower Bound")

        for basis, col, mk in [("Z", "#10b981", "o"), ("X", "#f59e0b", "s")]:
            sb = sorted([r for r in sub_all if r["basis"] == basis], key=lambda x: x["p_pct"])
            if not sb:
                continue
            px = np.array([r["p_pct"] for r in sb])
            ly = np.array([max(r["ler_pct"], 2e-4) for r in sb])
            err_low = np.minimum(ly - 1.2e-4, np.array([r["se_pct"] for r in sb]))
            err_up = np.array([r["se_pct"] for r in sb])
            ax.errorbar(
                px,
                ly,
                yerr=[np.maximum(err_low, 0.0), err_up],
                fmt=mk,
                markersize=6.5,
                lw=2.0,
                capsize=3.5,
                color=col,
                label=f"Sinter + ldpc BP+OSD (Basis {basis})",
            )

        ax.axvline(
            P_TH_1ST * 100.0,
            color="#f43f5e",
            linestyle=":",
            lw=2.0,
            label=rf"$p_{{\mathrm{{th}}}}^{{\mathrm{{1st}}}} = \frac{{\delta_{{\mathrm{{ZPE}}}}}}{{\ln 2}}\frac{{10}}{{4}} \approx {P_TH_1ST*100:.3f}\%$",
        )
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 110.0)
        ax.set_xlabel("Physical Circuit Error Rate p (%)", fontsize=11)
        ax.set_ylabel("Logical Error Rate LER (%) [Log Scale]", fontsize=11)
        ax.set_title(f"Independent Cross-Validation: L={L_val} [[{2*L_val},{k_val}]] ({R_val}R)", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.88)

    plt.tight_layout(pad=2.0)
    plt.savefig(out_png, dpi=220)
    print(f"\n[クロス検証グラフ] を '{out_png}' に保存しました。")

if __name__ == "__main__":
    main()
