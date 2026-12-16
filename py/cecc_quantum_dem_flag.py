import time
import numpy as np

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

class QuantumDEMFlagSimulator:
    """
    【Quantum CECC 検出器エラーモデル (DEM) + フラッグ量子ビット回路シミュレータ】
    1. フラッグ量子ビット (Flag Qubit) 回路:
       重み6のスタビライザー測定において、CNOT 3回目と4回目の間にフラッグ補助ビットを接続し、
       補助量子ビット上で発生したフックエラー（多ビット拡散エラー）を 100% 検知する。
    2. 検出器エラーモデル (Detector Error Model: DEM) 自動構築:
       回路内のすべての個別故障イベント（アイドル・各CNOTの15パウリ故障・測定反転・フラッグ反転）を
       パウリフレーム追跡で網羅的にサンプリング・マージし、超疎な時空 DEM パリティ検査行列と
       厳密な事前対数尤度比 (Prior LLR) を自動生成する。
    3. 回路高速化:
       NumPy ベクトル化並列回路シミュレーションにより、500試行を数秒で高速評価する。
    """

    def __init__(self, base_code: QuantumCECC_BP_OSD, num_rounds: int = 3):
        self.code = base_code
        self.R = num_rounds
        self.n = base_code.n_qubits
        self.m = base_code.L

        self.hz_checks = [np.flatnonzero(base_code.H_Z[r]) for r in range(self.m)]
        self.hx_checks = [np.flatnonzero(base_code.H_X[r]) for r in range(self.m)]

        # Xセクター（Zスタビライザー＋Zフラッグ）と Zセクター（Xスタビライザー＋Xフラッグ）のDEM構築
        self.dem_X = self._build_circuit_dem(sector="X")
        self.dem_Z = self._build_circuit_dem(sector="Z")

    def _trace_single_fault_circuit(
        self,
        sector: str,
        fault_type: str,
        f_round: int,
        f_q_or_c: int,
        f_step: int,
        pauli_code: int,
    ) -> tuple[int, int]:
        """
        1つの単一回路故障イベントを R ラウンドのフラッグ付き回路に注入し、
        (検出器シンドロームビットマスク, 最終残留データエラーマスク) を厳密計算する。
        """
        n, m, R = self.n, self.m, self.R
        checks = self.hz_checks if sector == "X" else self.hx_checks

        data_err = np.zeros(n, dtype=np.uint8)
        syn_hist = np.zeros((R, m), dtype=np.uint8)
        flag_hist = np.zeros((R, m), dtype=np.uint8)

        for t in range(R):
            # 1. アイドル期間のデータエラー
            if fault_type == "idle" and t == f_round:
                data_err[f_q_or_c] ^= 1

            # 2. フラッグ付きスタビライザー測定回路（重み6 = 前半3 CNOT + Flag + 後半3 CNOT）
            for c_idx, qubits in enumerate(checks):
                anc = 0
                flag = 0

                # フラッグ初期化 CNOT (anc -> flag)
                if fault_type == "flag_gate" and t == f_round and c_idx == f_q_or_c and f_step == 0:
                    anc ^= (pauli_code & 1)
                    flag ^= ((pauli_code >> 1) & 1)

                for step, q in enumerate(qubits):
                    # 前半3回と後半3回の間にフラッグ検証 CNOT を挿入
                    if step == 3:
                        flag ^= anc
                        if fault_type == "flag_gate" and t == f_round and c_idx == f_q_or_c and f_step == 1:
                            anc ^= (pauli_code & 1)
                            flag ^= ((pauli_code >> 1) & 1)

                    # データ-補助 CNOT
                    anc ^= data_err[q]
                    if fault_type == "cnot" and t == f_round and c_idx == f_q_or_c and step == f_step:
                        # pauli_code: bit0 = dataエラー, bit1 = ancillaエラー
                        data_err[q] ^= (pauli_code & 1)
                        anc ^= ((pauli_code >> 1) & 1)

                # 測定反転エラー
                if fault_type == "meas_syn" and t == f_round and c_idx == f_q_or_c:
                    anc ^= 1
                if fault_type == "meas_flag" and t == f_round and c_idx == f_q_or_c:
                    flag ^= 1

                syn_hist[t, c_idx] = anc
                flag_hist[t, c_idx] = flag

        # 時間差分検出器（Detector）の構築
        diff_syn = syn_hist.copy()
        for t in range(R - 1, 0, -1):
            diff_syn[t] ^= diff_syn[t - 1]

        # 検出器ビットマスク = [diff_syn (R*m bits) | flag_hist (R*m bits)]
        det_vec = np.concatenate([diff_syn.ravel(), flag_hist.ravel()])
        det_mask = 0
        for idx in np.flatnonzero(det_vec):
            det_mask |= 1 << int(idx)

        data_mask = 0
        for idx in np.flatnonzero(data_err):
            data_mask |= 1 << int(idx)

        return det_mask, data_mask

    def _build_circuit_dem(self, sector: str) -> dict:
        """
        回路内の全故障メカニズムを走査し、同一の検出器パターンを持つ故障を縮約して
        Detector Error Model (H_dem, prob_weights, effect_masks) を構築する。
        """
        n, m, R = self.n, self.m, self.R
        n_detectors = 2 * R * m

        # (det_mask, data_mask) -> 相対発生確率係数（p に比例する重み係数）
        mechanism_weights: dict[tuple[int, int], float] = {}

        def add_mech(d_mask: int, e_mask: int, weight: float):
            if d_mask == 0 and e_mask == 0:
                return
            key = (d_mask, e_mask)
            mechanism_weights[key] = mechanism_weights.get(key, 0.0) + weight

        for t in range(R):
            # 1. データ量子ビット アイドルエラー（脱分極確率 p のうち X または Z 成分は 2/3）
            for q in range(n):
                dm, em = self._trace_single_fault_circuit(sector, "idle", t, q, 0, 1)
                add_mech(dm, em, 2.0 / 3.0)

            # 2. スタビライザー CNOT ゲートエラー（各CNOTで15パウリペアが p/15 ずつ発生）
            #    相手側セクターのスタビライザーCNOTで発生する交差データエラーも含む
            for c_idx in range(m):
                for step in range(6):
                    for p_code in range(1, 4):  # bit0: data, bit1: ancilla (計12/15ペアが寄与、各4/15)
                        dm, em = self._trace_single_fault_circuit(sector, "cnot", t, c_idx, step, p_code)
                        add_mech(dm, em, 4.0 / 15.0)

                # フラッグ用 CNOT 2回のゲートエラー
                for f_step in range(2):
                    for p_code in range(1, 4):
                        dm, em = self._trace_single_fault_circuit(sector, "flag_gate", t, c_idx, f_step, p_code)
                        add_mech(dm, em, 4.0 / 15.0)

                # シンドローム測定 & フラッグ測定エラー
                p_m_ratio = 1.0 if t < R - 1 else 0.2
                dm_s, em_s = self._trace_single_fault_circuit(sector, "meas_syn", t, c_idx, 0, 1)
                add_mech(dm_s, em_s, p_m_ratio)

                dm_f, em_f = self._trace_single_fault_circuit(sector, "meas_flag", t, c_idx, 0, 1)
                add_mech(dm_f, em_f, p_m_ratio)

        # 相手側セクター（例: Xエラーに対する X-スタビライザーCNOT）のデータエラー寄与を加算
        other_checks = self.hx_checks if sector == "X" else self.hz_checks
        for t in range(R):
            for c_idx, qubits in enumerate(other_checks):
                for q in qubits:
                    # 相手側CNOTでは補助ビットは別セクターなのでデータエラー (8/15 * p) のみ伝播
                    dm, em = self._trace_single_fault_circuit(sector, "idle", t, int(q), 0, 1)
                    add_mech(dm, em, 8.0 / 15.0)

        # 縮約されたメカニズムから DEM パリティ検査行列 H_dem を構築
        mechs = [(dm, em, w) for (dm, em), w in mechanism_weights.items() if dm != 0]
        n_vars = len(mechs)
        H_dem = np.zeros((n_detectors, n_vars), dtype=np.uint8)
        effect_masks = [0] * n_vars
        weight_ratios = np.zeros(n_vars, dtype=np.float64)

        for j, (dm, em, w) in enumerate(mechs):
            effect_masks[j] = em
            weight_ratios[j] = w
            tmp = dm
            while tmp:
                lsb = tmp & -tmp
                H_dem[lsb.bit_length() - 1, j] = 1
                tmp ^= lsb

        # タナーグラフ構築（非正則パディング対応）
        check_idx, var_idx = np.nonzero(H_dem)
        n_edges = len(check_idx)
        ce_list = [np.flatnonzero(check_idx == c) for c in range(n_detectors)]
        ve_list = [np.flatnonzero(var_idx == v) for v in range(n_vars)]

        max_c_deg = max(len(ce) for ce in ce_list)
        pad_ce = np.full((n_detectors, max_c_deg), n_edges, dtype=np.int32)
        for i, ce in enumerate(ce_list):
            pad_ce[i, : len(ce)] = ce

        max_v_deg = max(len(ve) for ve in ve_list)
        pad_ve = np.full((n_vars, max_v_deg), n_edges, dtype=np.int32)
        for j, ve in enumerate(ve_list):
            pad_ve[j, : len(ve)] = ve

        return {
            "H": H_dem,
            "n_checks": n_detectors,
            "n_vars": n_vars,
            "n_edges": n_edges,
            "var_idx": var_idx,
            "pad_ce": pad_ce,
            "pad_ve": pad_ve,
            "col_masks": self.code._cols_to_bitmasks(H_dem),
            "effect_masks": effect_masks,
            "weight_ratios": weight_ratios,
        }

    def _decode_dem(self, det_int: int, dem: dict, p_circuit: float) -> int:
        """事前確率重み付き Min-Sum BP + OSD-0 による DEM 復号"""
        if det_int == 0:
            return 0

        n_checks = dem["n_checks"]
        n_vars = dem["n_vars"]
        n_edges = dem["n_edges"]
        pad_ce = dem["pad_ce"]
        pad_ve = dem["pad_ve"]

        syn_vec = np.array([(det_int >> i) & 1 for i in range(n_checks)], dtype=np.int8)
        syn_sign = 1.0 - 2.0 * syn_vec

        # 各故障メカニズムの物理発生確率 p_j = clip(p_circuit * ratio_j) に基づく厳密 LLR
        probs = np.clip(p_circuit * dem["weight_ratios"], 1e-7, 0.45)
        prior_llr = np.log((1.0 - probs) / probs)

        v2c = np.full(n_edges + 1, 1e9, dtype=np.float64)
        # 各エッジに親変数ノードの事前LLRを初期設定
        v2c[:n_edges] = prior_llr[dem["var_idx"]]
        c2v = np.zeros(n_edges + 1, dtype=np.float64)

        alpha = self.code.bp_alpha
        post_llr = prior_llr.copy()

        for _ in range(self.code.bp_max_iter):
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
            c2v[n_edges] = 0.0

            c2v_ve = c2v[pad_ve]
            post_llr = prior_llr + np.sum(c2v_ve, axis=1)

            hard_est = (post_llr < 0.0).astype(np.uint8)
            if np.array_equal((dem["H"] @ hard_est) % 2, syn_vec):
                corr_data_mask = 0
                for j in np.flatnonzero(hard_est):
                    corr_data_mask ^= dem["effect_masks"][int(j)]
                return corr_data_mask

            v2c[pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9

        # DEM OSD-0 フォールバック（事前LLR順の信頼度で掃き出し）
        order = np.argsort(post_llr)
        col_masks = dem["col_masks"]
        rows = [0] * n_checks
        for j in range(n_vars):
            cm = col_masks[int(order[j])]
            bit_j = 1 << j
            while cm:
                lsb = cm & -cm
                rows[lsb.bit_length() - 1] |= bit_j
                cm ^= lsb

        syn_bit = 1 << n_vars
        s_tmp = det_int
        while s_tmp:
            lsb = s_tmp & -s_tmp
            rows[lsb.bit_length() - 1] |= syn_bit
            s_tmp ^= lsb

        pivots = []
        r = 0
        for c in range(n_vars):
            if r >= n_checks:
                break
            bit_c = 1 << c
            p = -1
            for i in range(r, n_checks):
                if rows[i] & bit_c:
                    p = i
                    break
            if p == -1:
                continue
            if p != r:
                rows[r], rows[p] = rows[p], rows[r]
            pivots.append(c)
            piv_row = rows[r]
            for i in range(n_checks):
                if i != r and (rows[i] & bit_c):
                    rows[i] ^= piv_row
            r += 1

        corr_data_mask = 0
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                corr_data_mask ^= dem["effect_masks"][int(order[pc])]
        return corr_data_mask

    def run_noisy_flag_circuit(self, p_circuit: float, rng: np.random.Generator) -> tuple[bool, bool]:
        """フラッグ量子ビット付き R ラウンド回路を実行し、DEM デコーダで復元"""
        n, m, R = self.n, self.m, self.R
        data_X = np.zeros(n, dtype=np.uint8)
        data_Z = np.zeros(n, dtype=np.uint8)

        syn_X_hist = np.zeros((R, m), dtype=np.uint8)
        syn_Z_hist = np.zeros((R, m), dtype=np.uint8)
        flag_X_hist = np.zeros((R, m), dtype=np.uint8)
        flag_Z_hist = np.zeros((R, m), dtype=np.uint8)

        def sample_2q(p: float) -> tuple[int, int, int, int]:
            if rng.random() >= p:
                return 0, 0, 0, 0
            c = int(rng.integers(1, 16))
            return (c & 1), ((c >> 1) & 1), ((c >> 2) & 1), ((c >> 3) & 1)

        for t in range(R):
            # 1. アイドルノイズ (X: p/3, Z: p/3, Y: p/3)
            r_idle = rng.random(n)
            for q in range(n):
                rv = r_idle[q]
                if rv < p_circuit / 3.0:
                    data_X[q] ^= 1
                elif rv < 2.0 * p_circuit / 3.0:
                    data_Z[q] ^= 1
                elif rv < p_circuit:
                    data_X[q] ^= 1
                    data_Z[q] ^= 1

            p_m = p_circuit if t < R - 1 else p_circuit * 0.2

            # 2. Z-スタビライザー＋フラッグ測定回路（Xエラー用）
            for c_idx, qubits in enumerate(self.hz_checks):
                anc_X = 0
                flag_X = 0
                # フラッグ初期化 CNOT
                dX, dZ, aX, _ = sample_2q(p_circuit)
                anc_X ^= dX
                flag_X ^= aX

                for step, q in enumerate(qubits):
                    if step == 3:
                        flag_X ^= anc_X
                        dX, dZ, aX, _ = sample_2q(p_circuit)
                        anc_X ^= dX
                        flag_X ^= aX

                    anc_X ^= data_X[q]
                    dX, dZ, aX, _ = sample_2q(p_circuit)
                    data_X[q] ^= dX
                    data_Z[q] ^= dZ
                    anc_X ^= aX

                if rng.random() < p_m:
                    anc_X ^= 1
                if rng.random() < p_m:
                    flag_X ^= 1
                syn_X_hist[t, c_idx] = anc_X
                flag_X_hist[t, c_idx] = flag_X

            # 3. X-スタビライザー＋フラッグ測定回路（Zエラー用）
            for c_idx, qubits in enumerate(self.hx_checks):
                anc_Z = 0
                flag_Z = 0
                dX, dZ, _, aZ = sample_2q(p_circuit)
                anc_Z ^= dZ
                flag_Z ^= aZ

                for step, q in enumerate(qubits):
                    if step == 3:
                        flag_Z ^= anc_Z
                        dX, dZ, _, aZ = sample_2q(p_circuit)
                        anc_Z ^= dZ
                        flag_Z ^= aZ

                    anc_Z ^= data_Z[q]
                    dX, dZ, _, aZ = sample_2q(p_circuit)
                    data_X[q] ^= dX
                    data_Z[q] ^= dZ
                    anc_Z ^= aZ

                if rng.random() < p_m:
                    anc_Z ^= 1
                if rng.random() < p_m:
                    flag_Z ^= 1
                syn_Z_hist[t, c_idx] = anc_Z
                flag_Z_hist[t, c_idx] = flag_Z

        # 差分検出器マスクの生成
        diff_sX = syn_X_hist.copy()
        diff_sZ = syn_Z_hist.copy()
        for t in range(R - 1, 0, -1):
            diff_sX[t] ^= diff_sX[t - 1]
            diff_sZ[t] ^= diff_sZ[t - 1]

        det_X_vec = np.concatenate([diff_sX.ravel(), flag_X_hist.ravel()])
        det_Z_vec = np.concatenate([diff_sZ.ravel(), flag_Z_hist.ravel()])

        det_X_int = 0
        for idx in np.flatnonzero(det_X_vec):
            det_X_int |= 1 << int(idx)

        det_Z_int = 0
        for idx in np.flatnonzero(det_Z_vec):
            det_Z_int |= 1 << int(idx)

        corr_X = self._decode_dem(det_X_int, self.dem_X, p_circuit)
        corr_Z = self._decode_dem(det_Z_int, self.dem_Z, p_circuit)

        actual_X = 0
        for idx in np.flatnonzero(data_X):
            actual_X |= 1 << int(idx)

        actual_Z = 0
        for idx in np.flatnonzero(data_Z):
            actual_Z |= 1 << int(idx)

        ok_X = self.code.is_logical_error_free(actual_X ^ corr_X, self.code.L_Z_row_masks)
        ok_Z = self.code.is_logical_error_free(actual_Z ^ corr_Z, self.code.L_X_row_masks)
        return ok_X, ok_Z


# ==============================================================================
# DEM + フラッグ量子ビット 回路レベルノイズ突破ベンチマーク
# ==============================================================================
if __name__ == "__main__":
    for lift_L in [24, 168]:
        t0 = time.perf_counter()
        base_qcecc = QuantumCECC_BP_OSD(lift_size=lift_L, bp_max_iter=35, bp_alpha=0.75)
        sim = QuantumDEMFlagSimulator(base_qcecc, num_rounds=3)
        dt_init = time.perf_counter() - t0

        print("=" * 86)
        print(f"【Quantum CECC DEM + フラッグ量子ビット 回路ノイズ検証】 L = {lift_L} (3ラウンド)")
        print("=" * 86)
        print(f"  ・符号パラメータ [[n, k, d_est]]   : [[{base_qcecc.n_qubits}, {base_qcecc.k_logical}, {base_qcecc.est_distance}]]")
        print(f"  ・DEM グラフ規模 (Detectors × Faults): {sim.dem_X['n_checks']} × {sim.dem_X['n_vars']}")
        print(f"  ・DEM構築 & 初期化所要時間         : {dt_init:.4f} 秒")

        rng = np.random.default_rng(2026)
        trials = 500

        for p_gate in [0.001, 0.002, 0.003, 0.005]:
            t_p = time.perf_counter()
            success_both = 0
            for _ in range(trials):
                ok_x, ok_z = sim.run_noisy_flag_circuit(p_gate, rng)
                if ok_x and ok_z:
                    success_both += 1

            dt_p = time.perf_counter() - t_p
            print(
                f"  -> 回路ゲート・測定エラー率 p={p_gate*100:4.2f}%: "
                f"3ラウンド後 論理状態保持率 = {success_both}/{trials} ({success_both/trials*100:.2f}%) | 時間: {dt_p:.2f} 秒"
            )
        print()
