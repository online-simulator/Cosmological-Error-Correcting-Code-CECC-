import argparse
import os
import time
import numpy as np

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

class CECCStimExporter:
    """
    【Quantum CECC -> Stim (.stim) 回路エクスポータ】
    - クライン準巡回 QLDPC (H_X, H_Z) と中間フラッグ量子ビットを含む R ラウンドの
      フォールトトレラント量子メモリ実験回路を Stim 標準フォーマット (.stim) で出力する。
    - 出力された .stim ファイルは Google Stim / Sinter / PyMatching / ldpc (BP+OSD) で
      そのまま読み込み・DEM抽出・10万ショット以上の超高速シミュレーションが可能。
    """

    def __init__(self, base_code: QuantumCECC_BP_OSD, num_rounds: int = 3, p_noise: float = 0.002):
        self.code = base_code
        self.R = num_rounds
        self.p = p_noise
        self.n = base_code.n_qubits  # 2 * L
        self.m = base_code.L         # L
        self.k = base_code.k_logical # 4

        self.hz_checks = [list(map(int, np.flatnonzero(base_code.H_Z[r]))) for r in range(self.m)]
        self.hx_checks = [list(map(int, np.flatnonzero(base_code.H_X[r]))) for r in range(self.m)]

    def generate_stim_circuit_text(self, basis: str = "Z") -> str:
        """
        指定された論理基底（"Z" または "X"）の量子メモリ保持実験回路を Stim テキスト形式で生成する。
        - Z-スタビライザー補助・フラッグ: R (|0>) 初期化 -> CX data anc_z / CX anc_z flg_z -> M 測定
        - X-スタビライザー補助・フラッグ: RX (|+>) 初期化 -> CX anc_x data / CX anc_x flg_x -> MX 測定
        """
        if basis not in ("Z", "X"):
            raise ValueError("basis must be 'Z' or 'X'")

        n, m, R, p = self.n, self.m, self.R, self.p
        lines: list[str] = []

        data_q = list(range(0, n))
        anc_z_q = list(range(n, n + m))             # Z-スタビライザー補助 (Xエラー検出)
        flg_z_q = list(range(n + m, n + 2 * m))     # Z-フラッグ補助
        anc_x_q = list(range(n + 2 * m, n + 3 * m)) # X-スタビライザー補助 (Zエラー検出)
        flg_x_q = list(range(n + 3 * m, n + 4 * m)) # X-フラッグ補助

        lines.append("# ============================================================================")
        lines.append(f"# Quantum CECC (Klein Quasi-Cyclic QLDPC) [[{n}, {self.k}, {self.code.est_distance}]] Stim Circuit")
        lines.append(f"# Rounds: {R} | Physical Circuit Noise p: {p} | Memory Basis: {basis}")
        lines.append("# ============================================================================")

        for i, q in enumerate(data_q):
            lines.append(f"QUBIT_COORDS({i % self.m}, {i // self.m}, 0) {q}")
        for i in range(m):
            lines.append(f"QUBIT_COORDS({i}, 0, 1) {anc_z_q[i]}")
            lines.append(f"QUBIT_COORDS({i}, 1, 1) {flg_z_q[i]}")
            lines.append(f"QUBIT_COORDS({i}, 2, 1) {anc_x_q[i]}")
            lines.append(f"QUBIT_COORDS({i}, 3, 1) {flg_x_q[i]}")

        # 1. データ量子ビット初期化
        data_str = " ".join(map(str, data_q))
        if basis == "Z":
            lines.append(f"R {data_str}")
        else:
            lines.append(f"RX {data_str}")
        if p > 0:
            lines.append(f"DEPOLARIZE1({p}) {data_str}")
        lines.append("TICK")

        total_meas = 0
        round_meas_offsets: list[tuple[int, int, int, int]] = []

        all_anc_str = " ".join(map(str, anc_z_q + flg_z_q + anc_x_q + flg_x_q))
        anc_z_str = " ".join(map(str, anc_z_q))
        flg_z_str = " ".join(map(str, flg_z_q))
        anc_x_str = " ".join(map(str, anc_x_q))
        flg_x_str = " ".join(map(str, flg_x_q))

        # 2. R ラウンドのフラッグ付きスタビライザー抽出サイクル
        for t in range(R):
            lines.append(f"# --- Round {t + 1} / {R} ---")
            # Z系補助・フラッグは |0> リセット、X系補助・フラッグは |+> リセット
            lines.append(f"R {anc_z_str} {flg_z_str}")
            lines.append(f"RX {anc_x_str} {flg_x_str}")
            if p > 0:
                lines.append(f"DEPOLARIZE1({p}) {data_str} {all_anc_str}")
            lines.append("TICK")

            # フラッグ初期化 CNOT: 双方とも anc が制御、flg が標的
            # (Z系: |0>|0> -> |0>|0>, X系: |+>|+> -> |+>|+>)
            init_pairs = []
            for i in range(m):
                init_pairs.extend([anc_z_q[i], flg_z_q[i]])
                init_pairs.extend([anc_x_q[i], flg_x_q[i]])
            ip_str = " ".join(map(str, init_pairs))
            lines.append(f"CX {ip_str}")
            if p > 0:
                lines.append(f"DEPOLARIZE2({p}) {ip_str}")
            lines.append("TICK")

            # --- 2A. Z-スタビライザー測定ブロック (Xエラー検出: data -> anc_z) ---
            # フラッグ初期化 CNOT (anc_z -> flg_z)
            init_z = " ".join(f"{anc_z_q[i]} {flg_z_q[i]}" for i in range(m))
            lines.append(f"CX {init_z}")
            if p > 0:
                lines.append(f"DEPOLARIZE2({p}) {init_z}")
            lines.append("TICK")

            for step in range(6):
                if step == 3:
                    mid_z = " ".join(f"{anc_z_q[i]} {flg_z_q[i]}" for i in range(m))
                    lines.append(f"CX {mid_z}")
                    if p > 0:
                        lines.append(f"DEPOLARIZE2({p}) {mid_z}")
                    lines.append("TICK")

                step_z = " ".join(f"{self.hz_checks[c_idx][step]} {anc_z_q[c_idx]}" for c_idx in range(m))
                lines.append(f"CX {step_z}")
                if p > 0:
                    lines.append(f"DEPOLARIZE2({p}) {step_z}")
                lines.append("TICK")

            # --- 2B. X-スタビライザー測定ブロック (Zエラー検出: anc_x -> data) ---
            # Z-スタビライザー完了後に独立実行することでデータ量子ビット上のCNOT衝突を完全に防止
            init_x = " ".join(f"{anc_x_q[i]} {flg_x_q[i]}" for i in range(m))
            lines.append(f"CX {init_x}")
            if p > 0:
                lines.append(f"DEPOLARIZE2({p}) {init_x}")
            lines.append("TICK")

            for step in range(6):
                if step == 3:
                    mid_x = " ".join(f"{anc_x_q[i]} {flg_x_q[i]}" for i in range(m))
                    lines.append(f"CX {mid_x}")
                    if p > 0:
                        lines.append(f"DEPOLARIZE2({p}) {mid_x}")
                    lines.append("TICK")

                step_x = " ".join(f"{anc_x_q[c_idx]} {self.hx_checks[c_idx][step]}" for c_idx in range(m))
                lines.append(f"CX {step_x}")
                if p > 0:
                    lines.append(f"DEPOLARIZE2({p}) {step_x}")
                lines.append("TICK")

            # 測定エラー（Z系は X_ERROR + M、X系は Z_ERROR + MX）
            if p > 0:
                lines.append(f"X_ERROR({p}) {anc_z_str} {flg_z_str}")
                lines.append(f"Z_ERROR({p}) {anc_x_str} {flg_x_str}")

            lines.append(f"M {anc_z_str}")
            total_meas += m
            z_syn_end = total_meas

            lines.append(f"M {flg_z_str}")
            total_meas += m
            z_flg_end = total_meas

            lines.append(f"MX {anc_x_str}")
            total_meas += m
            x_syn_end = total_meas

            lines.append(f"MX {flg_x_str}")
            total_meas += m
            x_flg_end = total_meas

            round_meas_offsets.append((z_syn_end, z_flg_end, x_syn_end, x_flg_end))

            # 検出器（DETECTOR）の登録
            for i in range(m):
                rec_fz = -(total_meas - (z_flg_end - m + i))
                lines.append(f"DETECTOR({i}, 1, {t}, 1) rec[{rec_fz}]")

                rec_fx = -(total_meas - (x_flg_end - m + i))
                lines.append(f"DETECTOR({i}, 3, {t}, 2) rec[{rec_fx}]")

                if t == 0:
                    if basis == "Z":
                        rec_sz = -(total_meas - (z_syn_end - m + i))
                        lines.append(f"DETECTOR({i}, 0, {t}, 0) rec[{rec_sz}]")
                    else:
                        rec_sx = -(total_meas - (x_syn_end - m + i))
                        lines.append(f"DETECTOR({i}, 2, {t}, 0) rec[{rec_sx}]")
                else:
                    prev_z_end, _, prev_x_end, _ = round_meas_offsets[t - 1]
                    rec_sz_cur = -(total_meas - (z_syn_end - m + i))
                    rec_sz_prv = -(total_meas - (prev_z_end - m + i))
                    lines.append(f"DETECTOR({i}, 0, {t}, 0) rec[{rec_sz_cur}] rec[{rec_sz_prv}]")

                    rec_sx_cur = -(total_meas - (x_syn_end - m + i))
                    rec_sx_prv = -(total_meas - (prev_x_end - m + i))
                    lines.append(f"DETECTOR({i}, 2, {t}, 0) rec[{rec_sx_cur}] rec[{rec_sx_prv}]")

            lines.append("TICK")

        # 3. 最終データ量子ビットの破壊的射影測定 & 境界検出器 & 論理観測量
        lines.append("# --- Final Data Qubit Readout & Logical Observables ---")
        if p > 0:
            if basis == "Z":
                lines.append(f"X_ERROR({p}) {data_str}")
            else:
                lines.append(f"Z_ERROR({p}) {data_str}")

        if basis == "Z":
            lines.append(f"M {data_str}")
        else:
            lines.append(f"MX {data_str}")
        total_meas += n
        data_meas_end = total_meas

        last_z_end, _, last_x_end, _ = round_meas_offsets[-1]
        if basis == "Z":
            for i in range(m):
                rec_last_syn = -(total_meas - (last_z_end - m + i))
                data_recs = [f"rec[{-(total_meas - (data_meas_end - n + q))}]" for q in self.hz_checks[i]]
                lines.append(f"DETECTOR({i}, 0, {R}, 0) rec[{rec_last_syn}] " + " ".join(data_recs))

            for obs_idx in range(self.k):
                supp = np.flatnonzero(self.code.L_Z[obs_idx])
                obs_recs = [f"rec[{-(total_meas - (data_meas_end - n + int(q)))}]" for q in supp]
                lines.append(f"OBSERVABLE_INCLUDE({obs_idx}) " + " ".join(obs_recs))
        else:
            for i in range(m):
                rec_last_syn = -(total_meas - (last_x_end - m + i))
                data_recs = [f"rec[{-(total_meas - (data_meas_end - n + q))}]" for q in self.hx_checks[i]]
                lines.append(f"DETECTOR({i}, 2, {R}, 0) rec[{rec_last_syn}] " + " ".join(data_recs))

            for obs_idx in range(self.k):
                supp = np.flatnonzero(self.code.L_X[obs_idx])
                obs_recs = [f"rec[{-(total_meas - (data_meas_end - n + int(q)))}]" for q in supp]
                lines.append(f"OBSERVABLE_INCLUDE({obs_idx}) " + " ".join(obs_recs))

        return "\n".join(lines) + "\n"

    def export_to_file(self, filepath: str, basis: str = "Z") -> str:
        circuit_text = self.generate_stim_circuit_text(basis=basis)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(circuit_text)
        return circuit_text


# ==============================================================================
# CLI エントリポイント & Stim/PyMatching 連携テスト
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Quantum CECC -> Stim (.stim) 回路エクスポータ")
    parser.add_argument("--lift", type=int, default=48, help="クラインリフト周期 L (24, 48, 168 等)")
    parser.add_argument("--rounds", type=int, default=3, help="シンドローム測定ラウンド数")
    parser.add_argument("--noise", type=float, default=0.002, help="回路ゲート・測定物理エラー率 p")
    parser.add_argument("--basis", choices=["Z", "X"], default="Z", help="論理メモリ基底 (Z または X)")
    parser.add_argument("--out", default=None, help="出力 .stim ファイルパス")
    args = parser.parse_args()

    out_path = args.out or f"cecc_qldpc_L{args.lift}_R{args.rounds}_{args.basis}.stim"

    t0 = time.perf_counter()
    qcecc = QuantumCECC_BP_OSD(lift_size=args.lift)
    exporter = CECCStimExporter(qcecc, num_rounds=args.rounds, p_noise=args.noise)
    text = exporter.export_to_file(out_path, basis=args.basis)
    dt = time.perf_counter() - t0

    print("=" * 80)
    print(f"[Stim 回路エクスポート完了] -> '{out_path}' ({dt:.4f} 秒)")
    print("=" * 80)
    print(f"  ・符号パラメータ [[n, k, d_est]] : [[{qcecc.n_qubits}, {qcecc.k_logical}, {qcecc.est_distance}]]")
    print(f"  ・総量子ビット数 (データ+補助+フラッグ): {qcecc.n_qubits + 4 * qcecc.L} Qubits")
    print(f"  ・ラウンド数 / 物理ノイズ率    : {args.rounds} Rounds / p = {args.noise}")
    print(f"  ・出力ファイルサイズ             : {os.path.getsize(out_path):,} bytes ({len(text.splitlines())} 行)")

    # オプション: ローカルに stim がインストールされている場合は即座に検証・DEM抽出を実行
    try:
        import stim  # type: ignore

        circuit = stim.Circuit.from_file(out_path)
        dem = circuit.detector_error_model(decompose_errors=False)
        sampler = circuit.compile_detector_sampler()
        t_s = time.perf_counter()
        dets, obs = sampler.sample(shots=100_000, separate_observables=True)
        dt_s = time.perf_counter() - t_s
        print("\n[Stim ネイティブ検証 PASS]")
        print(
            f"  ・DEM 抽出成功: Detectors = {dem.num_detectors}, "
            f"Error Mechanisms = {dem.num_errors}, Observables = {dem.num_observables}"
        )
        print(f"  ・100,000 ショット高速サンプリング完了: {dt_s:.4f} 秒")
    except ImportError:
        print("\n[ヒント] `pip install stim pymatching` を実行すると、この .stim ファイルから")
        print("         100,000ショットの超高速サンプリングとDEM抽出を直接実行できます。")


if __name__ == "__main__":
    main()
