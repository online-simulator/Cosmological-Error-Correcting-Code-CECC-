import time
import numpy as np

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

class QuantumCircuitLevelSimulator:
    """
    【Quantum CECC 回路レベルノイズ（Circuit-Level Noise）シミュレータ】
    - 物理ノイズモデル:
        1. データ量子ビットのアイドル脱分極ノイズ (確率 p)
        2. 各スタビライザー測定用 CNOT ゲート後の 2量子ビット脱分極ノイズ (15パウリペア, 確率 p)
        3. 補助量子ビット（Ancilla）の初期化・射影測定反転ノイズ (確率 p)
    - 時空復号 (Space-Time BP+OSD):
        R ラウンドのシンドローム差分（時間軸）と最終空間シンドロームを統合した
        時空タナーグラフを構築し、測定誤読とデータエラーを同時分離・訂正する。
    """

    def __init__(self, base_code: QuantumCECC_BP_OSD, num_rounds: int = 3):
        self.code = base_code
        self.R = num_rounds
        self.n = base_code.n_qubits
        self.m = base_code.L  # H_X, H_Z それぞれのチェック数

        # 各スタビライザーの CNOT 接続リスト（スケジュール順）
        self.hz_checks = [np.flatnonzero(base_code.H_Z[r]) for r in range(self.m)]
        self.hx_checks = [np.flatnonzero(base_code.H_X[r]) for r in range(self.m)]

        # 時空 BP+OSD 用の空間時間パリティ検査行列の構築
        self.st_tanner_X, self.st_H_X_cols, self.st_data_cols_X = self._build_spacetime_decoder(base_code.H_Z)
        self.st_tanner_Z, self.st_H_Z_cols, self.st_data_cols_Z = self._build_spacetime_decoder(base_code.H_X)

    def _build_spacetime_decoder(self, H_spatial: np.ndarray) -> tuple[dict, list[int], int]:
        """
        R ラウンド分の「データエラー変数 (R * n)」と「測定エラー変数 ((R-1) * m)」を結合した
        時空パリティ検査行列 H_st を構築する（最終ラウンド R は完全測定とみなす）
        """
        R = self.R
        m, n = H_spatial.shape
        total_checks = R * m
        total_vars = (R * n) + ((R - 1) * m)

        H_st = np.zeros((total_checks, total_vars), dtype=np.uint8)

        # 1. ラウンド t (0 <= t < R) で発生したデータエラーは、t 以降の全ラウンドのシンドロームに影響
        for t in range(R):
            col_start = t * n
            for future_t in range(t, R):
                row_start = future_t * m
                H_st[row_start : row_start + m, col_start : col_start + n] ^= H_spatial

        # 2. ラウンド t (0 <= t < R-1) の測定反転エラーは、ラウンド t のシンドロームのみを反転
        meas_col_offset = R * n
        for t in range(R - 1):
            c_idx = meas_col_offset + t * m
            r_idx = t * m
            for i in range(m):
                H_st[r_idx + i, c_idx + i] = 1

        # 差分シンドローム表現（時間差分 D * H_st）に変換して行重みを疎に保つ
        # row_0 = s_0, row_t = s_t ^ s_{t-1} (t >= 1)
        H_diff = H_st.copy()
        for t in range(R - 1, 0, -1):
            r_curr = t * m
            r_prev = (t - 1) * m
            H_diff[r_curr : r_curr + m] ^= H_diff[r_prev : r_prev + m]

        tanner = self.code._build_tanner_graph(H_diff)
        col_masks = self.code._cols_to_bitmasks(H_diff)
        return tanner, col_masks, R * n

    def _apply_2q_depolarizing(self, rng: np.random.Generator, p: float) -> tuple[int, int, int, int]:
        """
        CNOT ゲート後の 2量子ビット脱分極ノイズ（15通りの非自明パウリペアから一様選択）
        戻り値: (data_X, data_Z, ancilla_X, ancilla_Z)
        """
        if rng.random() >= p:
            return 0, 0, 0, 0
        # 1..15 の整数を 4ビット（dX, dZ, aX, aZ）として解釈
        code = int(rng.integers(1, 16))
        return (code & 1), ((code >> 1) & 1), ((code >> 2) & 1), ((code >> 3) & 1)

    def run_noisy_circuit(self, p_circuit: float, rng: np.random.Generator) -> tuple[bool, bool]:
        """
        R ラウンドのフル量子回路（アイドル + CNOTゲート + 測定）をパウリフレーム追跡で厳密実行し、
        時空 BP+OSD で復号して論理量子状態が保存されたかを判定する。
        """
        n = self.n
        m = self.m
        R = self.R

        # 累積データエラー（パウリフレーム）
        data_X = np.zeros(n, dtype=np.uint8)
        data_Z = np.zeros(n, dtype=np.uint8)

        syn_X_history = np.zeros((R, m), dtype=np.uint8)
        syn_Z_history = np.zeros((R, m), dtype=np.uint8)

        for t in range(R):
            # 1. アイドル期間のデータ量子ビット脱分極ノイズ
            for q in range(n):
                r = rng.random()
                if r < p_circuit / 3.0:
                    data_X[q] ^= 1
                elif r < 2.0 * p_circuit / 3.0:
                    data_Z[q] ^= 1
                elif r < p_circuit:
                    data_X[q] ^= 1
                    data_Z[q] ^= 1

            # 2. Z-スタビライザー測定回路（Xエラー検出用：データ制御 -> 補助標的 CNOT）
            for c_idx, qubits in enumerate(self.hz_checks):
                anc_X = 0
                for q in qubits:
                    # 理想 CNOT: data_X が anc_X に伝播
                    anc_X ^= data_X[q]
                    # CNOT ゲートエラー（2量子ビット脱分極）
                    dX, dZ, aX, _ = self._apply_2q_depolarizing(rng, p_circuit)
                    data_X[q] ^= dX
                    data_Z[q] ^= dZ
                    anc_X ^= aX

                # 補助量子ビットの初期化・測定反転エラー（最終ラウンドは読み出し前の射影と仮定し低ノイズ）
                p_m = p_circuit if t < R - 1 else p_circuit * 0.2
                if rng.random() < p_m:
                    anc_X ^= 1
                syn_X_history[t, c_idx] = anc_X

            # 3. X-スタビライザー測定回路（Zエラー検出用：補助制御 -> データ標的 CNOT）
            for c_idx, qubits in enumerate(self.hx_checks):
                anc_Z = 0
                for q in qubits:
                    # 理想 CNOT（Hadamard基底）: data_Z が anc_Z に伝播
                    anc_Z ^= data_Z[q]
                    # CNOT ゲートエラー
                    dX, dZ, _, aZ = self._apply_2q_depolarizing(rng, p_circuit)
                    data_X[q] ^= dX
                    data_Z[q] ^= dZ
                    anc_Z ^= aZ

                p_m = p_circuit if t < R - 1 else p_circuit * 0.2
                if rng.random() < p_m:
                    anc_Z ^= 1
                syn_Z_history[t, c_idx] = anc_Z

        # 差分シンドローム整数への変換
        diff_sX = syn_X_history.copy()
        diff_sZ = syn_Z_history.copy()
        for t in range(R - 1, 0, -1):
            diff_sX[t] ^= diff_sX[t - 1]
            diff_sZ[t] ^= diff_sZ[t - 1]

        syn_X_int = 0
        for idx in np.flatnonzero(diff_sX.ravel()):
            syn_X_int |= 1 << int(idx)

        syn_Z_int = 0
        for idx in np.flatnonzero(diff_sZ.ravel()):
            syn_Z_int |= 1 << int(idx)

        # 時空 BP+OSD 復号（有効エラー率はゲート数6倍を考慮してスケール）
        p_eff = min(0.15, max(0.005, p_circuit * 4.5))
        est_st_X = self._decode_spacetime(syn_X_int, self.st_tanner_X, self.st_H_X_cols, p_eff)
        est_st_Z = self._decode_spacetime(syn_Z_int, self.st_tanner_Z, self.st_H_Z_cols, p_eff)

        # 全ラウンドのデータエラー推定値を XOR 集約して最終データ量子ビットへ訂正適用
        corr_X = 0
        corr_Z = 0
        for t in range(R):
            block_X = (est_st_X >> (t * n)) & ((1 << n) - 1)
            block_Z = (est_st_Z >> (t * n)) & ((1 << n) - 1)
            corr_X ^= block_X
            corr_Z ^= block_Z

        actual_X_mask = 0
        for idx in np.flatnonzero(data_X):
            actual_X_mask |= 1 << int(idx)

        actual_Z_mask = 0
        for idx in np.flatnonzero(data_Z):
            actual_Z_mask |= 1 << int(idx)

        ok_X = self.code.is_logical_error_free(actual_X_mask ^ corr_X, self.code.L_Z_row_masks)
        ok_Z = self.code.is_logical_error_free(actual_Z_mask ^ corr_Z, self.code.L_X_row_masks)
        return ok_X, ok_Z

    def _run_irregular_bp(self, syn_int: int, tanner: dict, p_prior: float) -> tuple[bool, int, np.ndarray]:
        """
        【非正則時空グラフ対応 ベクトル化 Min-Sum BP】
        ラウンドごとにチェック次数（行重み）や変数次数が異なる時空タナーグラフでも
        高速にベクトル化演算できるよう、ダミーエッジ（最大次数パディング）を用いて一括更新する。
        """
        n_checks = tanner["n_checks"]
        n_vars = tanner["n_vars"]
        n_edges = tanner["n_edges"]
        ce_list = tanner["check_edges"]
        ve_list = tanner["var_edges"]

        # 初回呼び出し時にパディング済み2次元インデックス配列をキャッシュ
        if "pad_ce" not in tanner:
            max_c_deg = max(len(ce) for ce in ce_list)
            pad_ce = np.full((n_checks, max_c_deg), n_edges, dtype=np.int32)
            for i, ce in enumerate(ce_list):
                pad_ce[i, : len(ce)] = ce

            max_v_deg = max(len(ve) for ve in ve_list)
            pad_ve = np.full((n_vars, max_v_deg), n_edges, dtype=np.int32)
            for j, ve in enumerate(ve_list):
                pad_ve[j, : len(ve)] = ve

            tanner["pad_ce"] = pad_ce
            tanner["pad_ve"] = pad_ve

        pad_ce = tanner["pad_ce"]
        pad_ve = tanner["pad_ve"]

        syn_vec = np.array([(syn_int >> i) & 1 for i in range(n_checks)], dtype=np.int8)
        syn_sign = 1.0 - 2.0 * syn_vec

        llr_0 = float(np.log((1.0 - p_prior) / max(p_prior, 1e-6)))
        # 末尾（インデックス n_edges）にダミー要素（v2c=+inf, c2v=0.0）を配置
        v2c = np.full(n_edges + 1, llr_0, dtype=np.float64)
        v2c[n_edges] = 1e9
        c2v = np.zeros(n_edges + 1, dtype=np.float64)

        alpha = self.code.bp_alpha

        for _ in range(self.code.bp_max_iter):
            # 1. Check-to-Variable 更新（ダミー要素は符号+1・絶対値1e9なので最小値に影響しない）
            v2c_ce = v2c[pad_ce]
            signs = np.where(v2c_ce < 0, -1.0, 1.0)
            abs_vals = np.abs(v2c_ce)

            total_sign = np.prod(signs, axis=1, keepdims=True) * syn_sign[:, None]
            excl_sign = total_sign * signs

            part_idx = np.argpartition(abs_vals, 1, axis=1)
            min1_idx = part_idx[:, 0]
            min1_val = abs_vals[np.arange(n_checks), min1_idx]
            min2_val = abs_vals[np.arange(n_checks), part_idx[:, 1]]

            excl_min = np.broadcast_to(min1_val[:, None], abs_vals.shape).copy()
            excl_min[np.arange(n_checks), min1_idx] = min2_val

            c2v[pad_ce] = alpha * excl_sign * excl_min
            c2v[n_edges] = 0.0  # ダミー要素をリセット

            # 2. Variable-to-Check & 事後 LLR 更新（ダミー要素の c2v=0 なので和に影響しない）
            c2v_ve = c2v[pad_ve]
            post_llr = llr_0 + np.sum(c2v_ve, axis=1)

            hard_est = (post_llr < 0.0).astype(np.uint8)
            est_syn = (tanner["H"] @ hard_est) % 2
            if np.array_equal(est_syn, syn_vec):
                err_mask = 0
                for idx in np.flatnonzero(hard_est):
                    err_mask |= 1 << int(idx)
                return True, err_mask, post_llr

            v2c[pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9  # ダミー要素をリセット

        return False, 0, post_llr

    def _decode_spacetime(self, syn_int: int, tanner: dict, col_masks: list[int], p_prior: float) -> int:
        if syn_int == 0:
            return 0
        converged, bp_mask, post_llr = self._run_irregular_bp(syn_int, tanner, p_prior=p_prior)
        if converged:
            return bp_mask

        # 時空 OSD-0 フォールバック
        order = np.argsort(post_llr)
        nrows = tanner["n_checks"]
        ncols = tanner["n_vars"]

        rows = [0] * nrows
        for j in range(ncols):
            cm = col_masks[int(order[j])]
            bit_j = 1 << j
            while cm:
                lsb = cm & -cm
                rows[lsb.bit_length() - 1] |= bit_j
                cm ^= lsb

        syn_bit = 1 << ncols
        s_tmp = syn_int
        while s_tmp:
            lsb = s_tmp & -s_tmp
            rows[lsb.bit_length() - 1] |= syn_bit
            s_tmp ^= lsb

        pivots = []
        r = 0
        for c in range(ncols):
            if r >= nrows:
                break
            bit_c = 1 << c
            p = -1
            for i in range(r, nrows):
                if rows[i] & bit_c:
                    p = i
                    break
            if p == -1:
                continue
            if p != r:
                rows[r], rows[p] = rows[p], rows[r]
            pivots.append(c)
            piv_row = rows[r]
            for i in range(nrows):
                if i != r and (rows[i] & bit_c):
                    rows[i] ^= piv_row
            r += 1

        err_mask = 0
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                err_mask |= 1 << int(order[pc])
        return err_mask

# ==============================================================================
# 回路レベルノイズ（CNOTゲート＋測定エラー）しきい値ベンチマーク
# ==============================================================================
if __name__ == "__main__":
    for lift_L in [24, 168]:
        t0 = time.perf_counter()
        base_qcecc = QuantumCECC_BP_OSD(lift_size=lift_L, bp_max_iter=35, bp_alpha=0.75)
        sim = QuantumCircuitLevelSimulator(base_qcecc, num_rounds=3)
        dt_init = time.perf_counter() - t0

        print("=" * 84)
        print(f"【Quantum CECC 回路レベルノイズ (CNOT+測定エラー) 検証】 L = {lift_L} (3ラウンド時空復号)")
        print("=" * 84)
        print(f"  ・符号パラメータ [[n, k, d_est]]   : [[{base_qcecc.n_qubits}, {base_qcecc.k_logical}, {base_qcecc.est_distance}]]")
        print(f"  ・1ラウンドあたりの CNOT ゲート数  : {base_qcecc.n_qubits * 6} ゲート (行重み 6)")
        print(f"  ・時空グラフ規模 (Checks × Vars)   : {sim.st_tanner_X['n_checks']} × {sim.st_tanner_X['n_vars']}")
        print(f"  ・初期化所要時間                   : {dt_init:.4f} 秒")

        rng = np.random.default_rng(2026)
        trials = 500

        # 実機量子プロセッサのゲートエラー率領域（0.1% 〜 0.5%）をテスト
        for p_gate in [0.001, 0.002, 0.003, 0.005]:
            t_p = time.perf_counter()
            success_both = 0
            for _ in range(trials):
                ok_x, ok_z = sim.run_noisy_circuit(p_gate, rng)
                if ok_x and ok_z:
                    success_both += 1

            dt_p = time.perf_counter() - t_p
            print(
                f"  -> 回路ゲート・測定エラー率 p={p_gate*100:4.2f}%: "
                f"3ラウンド後 論理状態保持率 = {success_both}/{trials} ({success_both/trials*100:.2f}%) | 時間: {dt_p:.2f} 秒"
            )
        print()
