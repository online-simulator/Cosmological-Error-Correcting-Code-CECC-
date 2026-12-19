import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import zeta, gamma

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================================================
# 1. 純粋第一原理定数の厳密定義 (Beal_Pillai.md & Collatz.md 準拠)
# ==============================================================================
PI = math.pi
E = math.e
LN2 = math.log(2.0)
LOG2_E = 1.0 / LN2
EULER_GAMMA = 0.5772156649015329
V_KLEIN = math.log(168.0 + 2.0 * PI)                # ~ 5.16068148

def xi_adelic(s):
    return (PI ** (-s / 2.0)) * float(gamma(s / 2.0)) * float(zeta(s))

XI_DIGITAL = xi_adelic(LOG2_E)
XI_ANALOG = xi_adelic(2.0)

DS0 = math.log2(1.0 + 1.0 / XI_DIGITAL) - math.log2(1.0 + 1.0 / XI_ANALOG)  # ~ -0.83667323
ZPE = -DS0 * LN2                                    # ~ 0.57993769
DELTA_ZPE = ZPE - EULER_GAMMA                       # ~ 0.00272203
ONE_PLUS_DS0 = 1.0 + DS0                            # ~ 0.16332677

# ==============================================================================
# 2. 統一マスター方程式からの CECC 回路レベル上界・下界の第一原理導出
# ==============================================================================
W_STAB = 6.0                                        # クライン準巡回 QLDPC 行重み w = 6
P_TH_1ST = (DELTA_ZPE / LN2) * (PI / 2.0)           # 第一原理しきい値 ~ 0.006171 (0.617%)
C_1ST = (2.0 * ONE_PLUS_DS0) / V_KLEIN              # 第一原理エントロピー前因子 ~ 0.06330

def cecc_first_principles_bounds(p_pct: float, L_arr: np.ndarray):
    """
    経験定数ゼロの第一原理論理エラー率の理論下界 r_lower(p, L) と理論上界 r_upper(p, L) [%]
    """
    p = p_pct / 100.0
    # 最適符号距離 (フック完全除去時 -> 理論下界)
    d_opt = np.maximum(2.0, L_arr * 0.5 * (1.0 - 1.0 / (2.0 * (W_STAB + 1.0))))
    # 最悪フック符号距離 (最悪経路時 -> 理論上界)
    d_worst = np.maximum(2.0, L_arr * 0.5 * (ZPE / LN2))

    haz_lower = C_1ST * L_arr * ((p / P_TH_1ST) ** (0.5 * (d_opt + 1.0)))
    haz_upper = (1.0 / LN2) * L_arr * ((p / P_TH_1ST) ** (0.5 * (d_worst + 1.0)))

    r_lower = 100.0 * (1.0 - np.exp(-haz_lower))
    r_upper = 100.0 * (1.0 - np.exp(-haz_upper))
    return r_lower, r_upper

# ==============================================================================
# 3. 付録 A.2 Stim 実測データセット (L = 3 .. 168)
# ==============================================================================
L_all = np.array([3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 48, 60, 72, 84, 96, 120, 144, 168])
ler_Z_500 = {
    0.10: np.array([7.00, 18.00, 0.80, 0.40, 1.40, 3.40, 2.40, 0.40, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    0.20: np.array([15.80, 25.60, 4.80, 5.40, 6.60, 6.80, 6.20, 1.20, 0.80, 1.00, 1.20, 0.60, 0.00, 0.80, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    0.30: np.array([20.40, 40.00, 8.40, 5.80, 10.80, 11.40, 9.00, 3.60, 1.60, 1.20, 3.40, 1.40, 1.20, 1.80, 0.00, 0.40, 0.00, 0.00, 0.00, 0.00]),
}
L_10k = np.array([3, 12, 24, 48])
ler_Z_10k = {
    0.10: np.array([7.240, 1.270, 0.170, 0.030]),
    0.20: np.array([14.470, 4.160, 1.100, 0.210]),
    0.30: np.array([22.090, 8.250, 3.190, 0.950]),
}

print("=" * 94)
print("  【CECC 付録A 第一原理検証】 経験定数ゼロの理論上界・下界 vs. Google Stim 実測値")
print("=" * 94)
print(f"・第一原理回路しきい値 p_th^(1st) = (δ_ZPE / ln 2) * (π/2) = {P_TH_1ST*100:.4f}% (経験値 0.62%)")
print(f"・第一原理エントロピー係数 C^(1st) = 2(1 + dS_0) / ln(168+2π) = {C_1ST:.5f} (経験値 0.065)")
print("-" * 94)
print(f"{'L':>4} | {'p=0.10% 理論下界':>16} | {'p=0.10% 実測(10k)':>17} | {'p=0.10% 理論上界':>16} | {'p=0.30% 理論下界':>16} | {'p=0.30% 実測(10k)':>17} | {'p=0.30% 理論上界':>16}")
print("-" * 94)

for idx, l_val in enumerate(L_10k):
    lo_01, up_01 = cecc_first_principles_bounds(0.10, np.array([float(l_val)]))
    lo_03, up_03 = cecc_first_principles_bounds(0.30, np.array([float(l_val)]))
    print(f"{l_val:4d} | {lo_01[0]:15.3f}% | {ler_Z_10k[0.10][idx]:16.3f}% | {up_01[0]:15.3f}% | "
          f"{lo_03[0]:15.3f}% | {ler_Z_10k[0.30][idx]:16.3f}% | {up_03[0]:15.3f}%")
print("=" * 94)

# ==============================================================================
# 4. 2パネル可視化 (cecc_first_principles_envelope.png)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=150)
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

L_grid = np.linspace(3, 168, 300)

# --- Panel 1: p = 0.10% における第一原理上界・下界サンドイッチ包絡線 ---
lo_1, up_1 = cecc_first_principles_bounds(0.10, L_grid)
ax1.fill_between(L_grid, lo_1, up_1, color="#06d6a0", alpha=0.18,
                 label=r"First-Principles Sandwich Band $[r_{\mathrm{lower}}, r_{\mathrm{upper}}]$ ($p=0.10\%$)")
ax1.plot(L_grid, up_1, "--", color="#ff6b6b", lw=1.8, label=r"First-Principles Upper Bound $r_{\mathrm{upper}}(0.10\%, L)$")
ax1.plot(L_grid, lo_1, "-", color="#06d6a0", lw=2.2, label=r"First-Principles Lower Bound $r_{\mathrm{lower}}(0.10\%, L)$")
ax1.plot(L_all, ler_Z_500[0.10], "o", color="#4cc9f0", alpha=0.75, markersize=5.0, label="Stim Empirical (500 shots)")
ax1.plot(L_10k, ler_Z_10k[0.10], "D", color="#ffd166", markersize=7.5, markeredgecolor="#ffffff", zorder=7, label="Stim High-Precision (10k shots)")

ax1.set_title("1. First-Principles Envelope vs. Stim Data (p = 0.10%, Zero Fitting)", fontsize=11.0, fontweight="bold", pad=10)
ax1.set_xlabel("Klein Lift Period L (Physical Qubits n = 2L)", fontsize=10)
ax1.set_ylabel("Logical Error Rate (LER) [%]", fontsize=10)
ax1.set_xlim(0, 175)
ax1.set_ylim(-0.8, 25.0)
ax1.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#3b4252", labelcolor="#e5e9f0", fontsize=7.9)

# --- Panel 2: p = 0.30% における第一原理上界・下界サンドイッチ包絡線 ---
lo_3, up_3 = cecc_first_principles_bounds(0.30, L_grid)
ax2.fill_between(L_grid, lo_3, up_3, color="#ffd166", alpha=0.18,
                 label=r"First-Principles Sandwich Band $[r_{\mathrm{lower}}, r_{\mathrm{upper}}]$ ($p=0.30\%$)")
ax2.plot(L_grid, up_3, "--", color="#ff6b6b", lw=1.8, label=r"First-Principles Upper Bound $r_{\mathrm{upper}}(0.30\%, L)$")
ax2.plot(L_grid, lo_3, "-", color="#ffd166", lw=2.2, label=r"First-Principles Lower Bound $r_{\mathrm{lower}}(0.30\%, L)$")
ax2.plot(L_all, ler_Z_500[0.30], "o", color="#4cc9f0", alpha=0.75, markersize=5.0, label="Stim Empirical (500 shots)")
ax2.plot(L_10k, ler_Z_10k[0.30], "D", color="#06d6a0", markersize=7.5, markeredgecolor="#ffffff", zorder=7, label="Stim High-Precision (10k shots)")

ax2.set_title("2. First-Principles Envelope vs. Stim Data (p = 0.30%, Zero Fitting)", fontsize=11.0, fontweight="bold", pad=10)
ax2.set_xlabel("Klein Lift Period L (Physical Qubits n = 2L)", fontsize=10)
ax2.set_ylabel("Logical Error Rate (LER) [%]", fontsize=10)
ax2.set_xlim(0, 175)
ax2.set_ylim(-1.2, 45.0)
ax2.legend(loc="upper right", facecolor="#0b0f17", edgecolor="#3b4252", labelcolor="#e5e9f0", fontsize=7.9)

plt.tight_layout(pad=2.0)
plt.savefig("cecc_first_principles_envelope.png", dpi=300, facecolor=fig.get_facecolor())
plt.show()
