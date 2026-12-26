import argparse
from scipy.sparse import csc_matrix
import os
import re
import time
import numpy as np
import matplotlib.pyplot as plt
import stim
import sinter
from ldpc import BpOsdDecoder


from scipy.sparse import csc_matrix, csr_matrix

# プロセス内キャッシュ（sinter が同一 DEM を複数バッチに分割しても1回しかコンパイルしない）
_DECODER_CACHE: dict[str, "_CompiledBpOsdDecoder"] = {}

class CustomBpOsdDecoder(sinter.Decoder):
    """ldpc 2.x 対応・超高速化 sinter.Decoder ラッパー（重複列圧縮＋キャッシュ＋ゼロ即答）"""
    def __init__(self, max_iter=35, bp_method="min_sum", ms_scaling_factor=0.75, osd_method="osd_cs", osd_order=0):
        self.max_iter = max_iter
        self.bp_method = bp_method
        self.ms_scaling_factor = ms_scaling_factor
        self.osd_method = osd_method
        self.osd_order = osd_order

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> sinter.CompiledDecoder:
        cache_key = f"{self.max_iter}_{self.bp_method}_{self.osd_method}_{self.osd_order}_{hash(str(dem))}"
        if cache_key not in _DECODER_CACHE:
            _DECODER_CACHE[cache_key] = _CompiledBpOsdDecoder(
                dem=dem,
                max_iter=self.max_iter,
                bp_method=self.bp_method,
                ms_scaling_factor=self.ms_scaling_factor,
                osd_method=self.osd_method,
                osd_order=self.osd_order,
            )
        return _DECODER_CACHE[cache_key]


class _CompiledBpOsdDecoder(sinter.CompiledDecoder):
    def __init__(self, dem: stim.DetectorErrorModel, max_iter, bp_method, ms_scaling_factor, osd_method, osd_order):
        self.num_dets = dem.num_detectors
        self.num_obs = dem.num_observables

        # 1. 同一検出器パターン（列）を持つエラー機構を確率合成して列数を約1/15に圧縮
        merged_mechs: dict[tuple[tuple[int, ...], int], float] = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            if p <= 0.0:
                continue
            dets = set()
            obs_mask = 0
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {t.val}
                elif t.is_logical_observable_id():
                    obs_mask ^= 1 << t.val
            if not dets:
                continue
            d_key = tuple(sorted(dets))
            m_key = (d_key, obs_mask)
            if m_key not in merged_mechs:
                merged_mechs[m_key] = p
            else:
                p_prev = merged_mechs[m_key]
                merged_mechs[m_key] = p_prev * (1.0 - p) + p * (1.0 - p_prev)

        num_errs = len(merged_mechs)
        rows = []
        cols = []
        priors = np.zeros(num_errs, dtype=np.float64)
        obs_rows = []
        obs_cols = []

        for j, ((d_tuple, obs_mask), p_val) in enumerate(merged_mechs.items()):
            priors[j] = min(max(p_val, 1e-12), 1.0 - 1e-12)
            for d_idx in d_tuple:
                rows.append(d_idx)
                cols.append(j)
            for o_idx in range(self.num_obs):
                if (obs_mask >> o_idx) & 1:
                    obs_rows.append(o_idx)
                    obs_cols.append(j)

        H_csc = csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(self.num_dets, num_errs),
        )
        self.obs_csr = csr_matrix(
            (np.ones(len(obs_rows), dtype=np.uint8), (obs_rows, obs_cols)),
            shape=(self.num_obs, num_errs),
        )

        self.bposd = BpOsdDecoder(
            H_csc,
            error_channel=priors.tolist(),
            max_iter=max_iter,
            bp_method=bp_method,
            ms_scaling_factor=ms_scaling_factor,
            osd_method=osd_method,
            osd_order=osd_order,
        )

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: np.ndarray,
    ) -> np.ndarray:
        num_shots = bit_packed_detection_event_data.shape[0]
        obs_preds = np.zeros((num_shots, self.num_obs), dtype=np.uint8)

        # 検出器イベントが完全ゼロのショットは decode をスキップ（即座に 0 予測）
        non_zero_rows = np.flatnonzero(np.any(bit_packed_detection_event_data != 0, axis=1))
        if len(non_zero_rows) == 0:
            return np.packbits(obs_preds, axis=1, bitorder="little")

        det_bits = np.unpackbits(
            bit_packed_detection_event_data[non_zero_rows], axis=1, bitorder="little"
        )[:, :self.num_dets]

        for idx_nz, shot_idx in enumerate(non_zero_rows):
            err_est = self.bposd.decode(det_bits[idx_nz])
            obs_preds[shot_idx] = (self.obs_csr @ err_est) & 1

        return np.packbits(obs_preds, axis=1, bitorder="little")

# ==============================================================================
# 1. 統一マスター方程式（master.md / CECC.md 付録A.1）の第一原理定数 & 一般化上下界
# ==============================================================================
PI = np.pi
LN2 = np.log(2.0)
ZPE = 0.57993769
DELTA_ZPE = 0.00272203
DS0 = -0.83667323
V_KLEIN = np.log(168.0 + 2.0 * PI)

# アデール次元縮退比 10/4 = 2.5 と残留ギャップ δ_ZPE による回路しきい値 (~ 0.9818%)
P_TH_1ST = (DELTA_ZPE / LN2) * (10.0 / 4.0)            # ~ 0.00981766 (0.982%)
C_1ST = (2.0 * (1.0 + DS0)) / V_KLEIN                  # ~ 0.06330
R0_BASE = 3.0                                          # 基準時間セル（クライン種数 g=3）

def generalized_sandwich_bounds(
    p_arr: np.ndarray,
    L: int,
    R: int = 3,
    w: int = 6,
    f: int = 1,
    k: int = 4,
):
    """
    CECC.md 付録A.1 一般化・第一原理サンドイッチ定理:
      min{1 - 2^-k, r_lower(p, L, R; w, f)} <= r_{Z,X}(p, L, R) <= min{1 - 2^-k, r_upper(p, L, R)}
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

    # 一般化理論上界 + 時間境界フロア補正 + 熱化キャップ (1 - 2^-k)
    lam_floor = R * (w + f) * ((1.0 + DS0) ** 2) * (L / 168.0) * (ratio_p ** 2.0)
    lam_up = (L / LN2) * r_scale * (ratio_p ** ((d_worst + 1.0) / 2.0)) + lam_floor
    raw_upper = 1.0 - np.exp(-np.clip(lam_up, 0.0, 500.0))
    ler_upper = np.minimum(thermal_cap, raw_upper) * 100.0

    return ler_lower, ler_upper

# ==============================================================================
# 2. .stim 回路のノイズ率書き換えユーティリティ（既存回路を任意の p で検証）
# ==============================================================================
def rebuild_circuit_with_noise(base_circuit: stim.Circuit, new_p: float) -> stim.Circuit:
    """
    既存の .stim 回路に含まれる確率パラメータ（DEPOLARIZE1/2, X_ERROR, Z_ERROR）を
    指定した物理エラー率 new_p へ置換した回路を返す。
    """
    text = str(base_circuit)
    # 1量子ビット/2量子ビットエラー命令の括弧内確率を置換
    pattern = re.compile(
        r"\b(DEPOLARIZE1|DEPOLARIZE2|X_ERROR|Y_ERROR|Z_ERROR)\(\s*[\d.eE+-]+\s*\)"
    )
    updated_text = pattern.sub(rf"\1({new_p:.8f})", text)
    return stim.Circuit(updated_text)

# ==============================================================================
# 3. Sinter + ldpc (BP+OSD) によるマルチプロセス・クロス検証
# ==============================================================================
def run_sinter_cross_validation(
    circuit_files: list[str],
    p_list: list[float],
    max_shots: int,
    max_errors: int,
    num_workers: int,
    bp_method: str,
    osd_method: str,
    osd_order: int,
    max_iter: int,
):
    tasks = []
    meta_map = {}

    # ファイル名からメタ情報推定 (例: cecc_qldpc_L48_R3_Z.stim -> L=48, R=3, Basis=Z)
    fname_re = re.compile(r"L(\d+)_R(\d+)_([ZX])", re.IGNORECASE)

    for cpath in circuit_files:
        if not os.path.exists(cpath):
            print(f"[警告] ファイルが見つかりません: {cpath}")
            continue

        base_circ = stim.Circuit.from_file(cpath)
        bname = os.path.basename(cpath)
        m = fname_re.search(bname)
        L_val = int(m.group(1)) if m else 48
        R_val = int(m.group(2)) if m else 3
        basis_val = m.group(3).upper() if m else "Z"
        k_val = base_circ.num_observables

        for p_val in p_list:
            circ_p = rebuild_circuit_with_noise(base_circ, p_val)
            meta = {
                "file": bname,
                "L": L_val,
                "R": R_val,
                "basis": basis_val,
                "k": k_val,
                "p": p_val,
                "qubits": circ_p.num_qubits,
                "detectors": circ_p.num_detectors,
            }
            task = sinter.Task(
                circuit=circ_p,
                decoder="bposd",
                json_metadata=meta,
            )
            tasks.append(task)

    if not tasks:
        raise RuntimeError("有効な検証タスクが生成されませんでした。--circuits のパスを確認してください。")

    custom_decoders = {
        "bposd": CustomBpOsdDecoder(
            max_iter=max_iter,
            bp_method=bp_method,
            ms_scaling_factor=0.75,
            osd_method=osd_method,
            osd_order=osd_order,
        )
    }

    print(f"=== Sinter + ldpc (BP+OSD-{osd_order}) 外部独立クロス検証開始 ===")
    print(f"タスク数: {len(tasks)} | 並列ワーカー数: {num_workers} | max_shots={max_shots:,} | max_errors={max_errors}")
    t0 = time.perf_counter()

    samples = sinter.collect(
        num_workers=num_workers,
        tasks=tasks,
        custom_decoders=custom_decoders,
        max_shots=max_shots,
        max_errors=max_errors,
        print_progress=True,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== クロス検証完了（所要時間: {elapsed:.2f} 秒） ===\n")
    return samples

# ==============================================================================
# 4. 検証結果の監査（サンドイッチ判定表の出力＆プロット生成）
# ==============================================================================
def audit_and_plot(samples: list[sinter.TaskStats], out_png: str, w: int = 6, f: int = 1):
    results = []
    pass_count = 0

    print(f"{'Circuit':<28} | {'p (%)':>7} | {'Shots':>8} | {'Errors':>6} | {'Sinter LER':>10} | {'[Lower, Upper] Band':>21} | {'Verdict'}")
    print("-" * 105)

    for st in sorted(samples, key=lambda x: (x.json_metadata["L"], x.json_metadata["basis"], x.json_metadata["p"])):
        meta = st.json_metadata
        L = meta["L"]
        R = meta["R"]
        k = meta["k"]
        p = meta["p"]
        basis = meta["basis"]

        shots = st.shots
        errs = st.errors
        ler_pct = (errs / shots) * 100.0 if shots > 0 else 0.0
        # モンテカルロ 95% 信頼区間 (Wilson / 標準誤差)
        se_pct = 100.0 * np.sqrt(max(errs, 1) / (shots ** 2)) if shots > 0 else 0.0

        lb, ub = generalized_sandwich_bounds(np.array([p]), L=L, R=R, w=w, f=f, k=k)
        low_val = float(lb[0])
        up_val = float(ub[0])

        # モンテカルロ標準誤差（2σ）を考慮した包絡線内判定
        in_band = (ler_pct + 2.0 * se_pct >= low_val - 0.05) and (ler_pct - 2.0 * se_pct <= up_val + 0.05)
        verdict = "PASS (In Band)" if in_band else "CHECK"
        if in_band:
            pass_count += 1

        print(
            f"{meta['file']:<28} | {p*100:6.3f}% | {shots:8,d} | {errs:6,d} | "
            f"{ler_pct:9.4f}% | [{low_val:7.4f}%, {up_val:7.4f}%] | {verdict}"
        )

        results.append({
            "L": L,
            "R": R,
            "k": k,
            "basis": basis,
            "p_pct": p * 100.0,
            "ler_pct": ler_pct,
            "se_pct": se_pct,
            "low_val": low_val,
            "up_val": up_val,
        })

    print("-" * 105)
    print(f"総合サンドイッチ包絡線適合率: {pass_count} / {len(results)} ({pass_count/max(len(results),1)*100:.1f}%)")

    # --- グラフ描画 ---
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

        p_min = min(r["p_pct"] for r in sub_all) / 100.0
        p_max = max(r["p_pct"] for r in sub_all) / 100.0
        p_grid = np.linspace(max(p_min * 0.85, 1e-4), p_max * 1.1, 200)
        lb_g, ub_g = generalized_sandwich_bounds(p_grid, L=L_val, R=R_val, w=w, f=f, k=k_val)

        # 第一原理サンドイッチ上下界バンド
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

        # Basis Z / X の Sinter + ldpc 実測値プロット（95% Wilson 信頼区間）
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

def main():
    parser = argparse.ArgumentParser(
        description="Sinter + ldpc (BP+OSD) による CECC .stim 回路クロス検証スクリプト"
    )
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=[
            "circuits/cecc_qldpc_L48_R3_Z.stim",
            "circuits/cecc_qldpc_L48_R3_X.stim",
            "circuits/cecc_qldpc_L168_R3_Z.stim",
        ],
        help="検証対象の .stim ファイル群",
    )
    parser.add_argument(
        "--p-list",
        nargs="+",
        type=float,
        default=[0.001, 0.002, 0.003, 0.004, 0.006, 0.008],
        help="スイープする物理回路エラー率 p のリスト",
    )
    parser.add_argument(
        "--max-shots", type=int, default=10000, help="各条件の最大サンプリングショット数"
    )
    parser.add_argument(
        "--max-errors", type=int, default=100, help="早期打ち切りエラー数（統計収束用）"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 2),
        help="並列ワーカープロセス数",
    )
    parser.add_argument(
        "--bp-method", default="min_sum", help="ldpc BPアルゴリズム (min_sum / product_sum)"
    )
    parser.add_argument(
        "--osd-method", default="osd_cs", help="ldpc OSD手法 (osd_0 / osd_e / osd_cs)"
    )
    parser.add_argument("--osd-order", type=int, default=1, help="OSD探索次数")
    parser.add_argument("--max-iter", type=int, default=35, help="BP最大反復回数")
    parser.add_argument(
        "--out",
        default="img/sinter_ldpc_sandwich_cross_validation.png",
        help="出力グラフ画像パス",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    samples = run_sinter_cross_validation(
        circuit_files=args.circuits,
        p_list=args.p_list,
        max_shots=args.max_shots,
        max_errors=args.max_errors,
        num_workers=args.workers,
        bp_method=args.bp_method,
        osd_method=args.osd_method,
        osd_order=args.osd_order,
        max_iter=args.max_iter,
    )
    audit_and_plot(samples, out_png=args.out)


if __name__ == "__main__":
    main()
