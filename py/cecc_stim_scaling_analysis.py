import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# 1. 全実測データセットの格納 (500 shots & 10,000 shots)
# ==============================================================================
# L_vals: テストした全リフト周期
L_500 = np.array([3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 36, 48, 60, 72, 84, 96, 120, 144, 168])

# basis Z 論理エラー率 [%] (500 shots)
ler_Z_500 = {
    0.10: np.array([7.00, 18.00, 0.80, 0.40, 1.40, 3.40, 2.40, 0.40, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    0.20: np.array([15.80, 25.60, 4.80, 5.40, 6.60, 6.80, 6.20, 1.20, 0.80, 1.00, 0.60, 0.00, 0.80, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    0.30: np.array([20.40, 40.00, 8.40, 5.80, 10.80, 11.40, 9.00, 3.60, 1.60, 1.20, 1.40, 1.20, 1.80, 0.00, 0.40, 0.00, 0.00, 0.00, 0.00]),
}

# basis X 論理エラー率 [%] (500 shots)
ler_X_500 = {
    0.10: np.array([5.40, 18.80, 24.20, 26.60, 35.00, 39.20, 41.00, 43.20, 51.00, 58.20, 54.20, 59.00, 65.80, 69.80, 77.40, 80.40, 83.00, 85.00, 89.40]),
    0.20: np.array([16.80, 25.40, 43.20, 53.60, 57.40, 68.00, 64.60, 67.80, 76.80, 78.00, 80.00, 82.40, 86.40, 89.00, 88.40, 87.60, 95.00, 91.80, 93.80]),
    0.30: np.array([19.00, 38.80, 57.80, 63.40, 70.40, 78.20, 81.20, 80.20, 84.60, 87.00, 87.00, 91.60, 91.80, 92.20, 93.20, 94.60, 93.40, 93.60, 95.20]),
}

# 高精度 10,000 shots 実測点 (L = 3, 12, 24, 48)
L_10k = np.array([3, 12, 24, 48])
ler_Z_10k = {
    0.10: np.array([7.240, 1.270, 0.170, 0.030]),
    0.20: np.array([14.470, 4.160, 1.100, 0.210]),
    0.30: np.array([22.090, 8.250, 3.190, 0.950]),
}
ler_X_10k = {
    0.10: np.array([7.230, 28.990, 46.800, 60.810]),
    0.20: np.array([14.190, 47.940, 69.440, 81.520]),
    0.30: np.array([21.250, 62.350, 81.140, 90.300]),
}

# ==============================================================================
# 2. 理論一般式モデル r_Z(p, L) と r_X(p, L)
# ==============================================================================
def theoretical_r_Z(p_pct: float, L_arr: np.ndarray) -> np.ndarray:
    """
    Z基底（フル距離保護・しきい値以下）の理論論理エラー率曲線 [%]
    r_Z(p, L) = 100 * (1 - exp(-C_Z * L * (p / p_th_Z)^((d_eff + 1)/2)))
    """
    p = p_pct / 100.0
    p_th_Z = 0.0062  # 実効回路しきい値 ~ 0.62%
    d_eff = np.maximum(2.0, 0.44 * L_arr)
    exponent = 0.5 * (d_eff + 1.0)
    hazard = 0.065 * L_arr * ((p / p_th_Z) ** exponent)
    return 100.0 * (1.0 - np.exp(-hazard))

def theoretical_r_X(p_pct: float, L_arr: np.ndarray) -> np.ndarray:
    """
    X基底（未検知フックエラー縮退モード）の理論論理エラー率曲線 [%]
    r_X(p, L) = 100 * (1 - exp(-C_X * L^0.78 * (p / p_th_X)^1.15))
    """
    p = p_pct / 100.0
    p_th_X = 0.00085
    hazard = 0.022 * (L_arr ** 0.76) * ((p / p_th_X) ** 1.05)
    return 100.0 * (1.0 - np.exp(-hazard))

# ==============================================================================
# 3. 2パネル統合可視化 (cecc_stim_scaling_analysis.png)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=150)
fig.patch.set_facecolor("#0b0f17")

for ax in (ax1, ax2):
    ax.set_facecolor("#131824")
    ax.tick_params(colors="#d8dee9", labelsize=9.5)
    ax.xaxis.label.set_color("#e5e9f0")
    ax.yaxis.label.set_color("#e5e9f0")
    ax.title.set_color("#ffffff")
    for spine in ax.spines.values():
        spine.set_color("#3b4252")
    ax.grid(True, linestyle="--", alpha=0.28, color="#81a1c1")

L_smooth = np.linspace(3, 168, 300)

# --- 左パネル: Basis Z vs Basis X 全スケール比較 (p = 0.10% & 0.30%) ---
# Basis X (500 shots & 10k shots & Theory)
ax1.plot(L_500, ler_X_500[0.10], "o", color="#ff6b6b", alpha=0.55, markersize=4.5, label="Basis X Empirical (500 shots, p=0.10%)")
ax1.plot(L_10k, ler_X_10k[0.10], "s", color="#ff6b6b", markersize=7.5, markeredgecolor="#ffffff", label="Basis X High-Precision (10k shots, p=0.10%)")
ax1.plot(L_smooth, theoretical_r_X(0.10, L_smooth), "--", color="#ff8787", lw=2.0, label=r"Analytical Model $r_X(p, L)$ (Hook-Limited Regime)")

# Basis Z (500 shots & 10k shots & Theory)
ax1.plot(L_500, ler_Z_500[0.10], "o", color="#06d6a0", alpha=0.65, markersize=4.5, label="Basis Z Empirical (500 shots, p=0.10%)")
ax1.plot(L_10k, ler_Z_10k[0.10], "D", color="#06d6a0", markersize=7.5, markeredgecolor="#ffffff", label="Basis Z High-Precision (10k shots, p=0.10%)")
ax1.plot(L_smooth, theoretical_r_Z(0.10, L_smooth), "-", color="#4cc9f0", lw=2.5, label=r"Analytical Lower Bound $r_Z(p, L)$ (Sub-Threshold)")

# L=3 での一致点注釈
ax1.annotate(
    "L=3 Symmetry Point\nr_Z = 7.24% ≈ r_X = 7.23%",
    xy=(3, 7.24),
    xytext=(16, 16.0),
    arrowprops=dict(arrowstyle="->", color="#ffd166", lw=1.4),
    color="#ffd166",
    fontsize=8.5,
    fontweight="bold",
)

# L=72..168 でのエラーゼロ達成注釈
ax1.annotate(
    "Basis Z: 0.00% LER Achieved\n(0/500 errors for L = 72..168)",
    xy=(96, 0.0),
    xytext=(78, 18.0),
    arrowprops=dict(arrowstyle="->", color="#06d6a0", lw=1.4),
    color="#06d6a0",
    fontsize=8.5,
    fontweight="bold",
)

ax1.set_title("1. Basis Z vs. Basis X Scaling & Analytical Models (p = 0.10%)", fontsize=11.0, fontweight="bold", pad=10)
ax1.set_xlabel("Klein Lift Period L (Physical Qubits n = 2L)", fontsize=10)
ax1.set_ylabel("Logical Error Rate (LER) [%]", fontsize=10)
ax1.set_xlim(0, 175)
ax1.set_ylim(-3, 102)
ax1.legend(loc="center right", facecolor="#0b0f17", edgecolor="#3b4252", labelcolor="#e5e9f0", fontsize=7.8)

# --- 右パネル: Basis Z しきい値以下抑制の拡大図 (p = 0.10%, 0.20%, 0.30%) ---
colors_p = {0.10: "#06d6a0", 0.20: "#4cc9f0", 0.30: "#ffd166"}
for p_val, col in colors_p.items():
    # 500 shots (薄い丸) + 10k shots (濃いダイヤ) + 理論曲線
    ax2.plot(L_500, ler_Z_500[p_val], "o", color=col, alpha=0.45, markersize=4.5)
    ax2.plot(L_10k, ler_Z_10k[p_val], "D", color=col, markersize=7.0, markeredgecolor="#ffffff", label=f"Empirical 10k/500 shots (p = {p_val:.2f}%)")
    ax2.plot(L_smooth, theoretical_r_Z(p_val, L_smooth), "--", color=col, lw=2.0, alpha=0.9)

ax2.axhline(0.0, color="#81a1c1", linestyle=":", lw=1.2)
ax2.annotate(
    "L=48 [[96, 4, 22]] (10k shots)\np=0.10%: 0.030% LER (99.97%)\np=0.20%: 0.210% LER (99.79%)\np=0.30%: 0.950% LER (99.05%)",
    xy=(48, 0.95),
    xytext=(62, 11.5),
    arrowprops=dict(arrowstyle="->", color="#ffd166", lw=1.4),
    color="#e5e9f0",
    fontsize=8.3,
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0b0f17", edgecolor="#3b4252", alpha=0.9),
)

ax2.set_title("2. Basis Z Sub-Threshold Suppression Across Noise Rates (L = 3..168)", fontsize=11.0, fontweight="bold", pad=10)
ax2.set_xlabel("Klein Lift Period L (Physical Qubits n = 2L)", fontsize=10)
ax2.set_ylabel("Basis Z Logical Error Rate (LER) [%]", fontsize=10)
ax2.set_xlim(0, 175)
ax2.set_ylim(-1.0, 26.0)
ax2.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#3b4252", labelcolor="#e5e9f0", fontsize=8.3)

plt.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.11, wspace=0.20)
plt.savefig("cecc_stim_scaling_analysis.png", dpi=300, facecolor=fig.get_facecolor())
plt.show()
