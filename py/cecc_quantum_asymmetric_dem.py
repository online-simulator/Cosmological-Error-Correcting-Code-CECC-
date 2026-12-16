import time
import numpy as np

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD

class AsymmetricQuantumCircuitDEM:
    """
    【非対称ノイズ（ゲートエラー p_gate ≠ 読み出しエラー p_meas）対応 厳密回路 DEM シミュレータ】
    - ゲート・アイドル故障と、補助・フラッグ・最終データ読み出し故障の確率重みを分離保持
    - 読み出しボトルネック環境（例: p_gate = 0.1%, p_meas = 1.0%〜2.0%）での
      論理エラー抑制性能（ラウンド数 R=3 vs R=5）を厳密評価する。
    """

    def __init__(self, base_code: QuantumCECC_BP_OSD, num_rounds: int = 3):
        self.code = base_code
        self.R = num_rounds
        self.n = base_code.n_qubits
        self.m = base_code.L

        self.hz_checks = [np.flatnonzero(base_code.H_Z[r]) for r in range(self.m)]
        self.hx_checks = [np.flatnonzero(base_code.H_X[r]) for r in range(self.m)]

        self.dem_X, self.dem_Z = self._build_exact_coupled_dems()

    def _simulate_single_fault_both_sectors(
        self,
        fault_kind: str,
        f_t: int,
        f_idx: int,
        f_step: int,
        p15: int,
    ) -> tuple[int, int, int, int]:
        n, m, R = self.n, self.m, self.R
        dX = np.zeros(n, dtype=np.uint8)
        dZ = np.zeros(n, dtype=np.uint8)

        sX_hist = np.zeros((R, m), dtype=np.uint8)
        sZ_hist = np.zeros((R, m), dtype=np.uint8)
        fX_hist = np.zeros((R, m), dtype=np.uint8)
        fZ_hist = np.zeros((R, m), dtype=np.uint8)

        e_dX = p15 & 1
        e_dZ = (p15 >> 1) & 1
        e_aX = (p15 >> 2) & 1
        e_aZ = (p15 >> 3) & 1

        for t in range(R):
            if fault_kind == "idle" and t == f_t:
                dX[f_idx] ^= e_dX
                dZ[f_idx] ^= e_dZ

            if t < R - 1:
                for c_idx, qubits in enumerate(self.hz_checks):
                    aX, aZ, flgX = 0, 0, 0
                    if fault_kind == "z_flag_init" and t == f_t and c_idx == f_idx:
                        aX ^= e_dX
                        aZ ^= e_dZ
                        flgX ^= e_aX

                    for step, q in enumerate(qubits):
                        if step == 3:
                            flgX ^= aX
                            if fault_kind == "z_flag_mid" and t == f_t and c_idx == f_idx:
                                aX ^= e_dX
                                aZ ^= e_dZ
                                flgX ^= e_aX

                        aX ^= dX[q]
                        dZ[q] ^= aZ
                        if fault_kind == "z_cnot" and t == f_t and c_idx == f_idx and step == f_step:
                            dX[q] ^= e_dX
                            dZ[q] ^= e_dZ
                            aX ^= e_aX
                            aZ ^= e_aZ

                    if fault_kind == "z_meas_syn" and t == f_t and c_idx == f_idx:
                        aX ^= 1
                    if fault_kind == "z_meas_flg" and t == f_t and c_idx == f_idx:
                        flgX ^= 1
                    sX_hist[t, c_idx] = aX
                    fX_hist[t, c_idx] = flgX

                for c_idx, qubits in enumerate(self.hx_checks):
                    aX, aZ, flgZ = 0, 0, 0
                    if fault_kind == "x_flag_init" and t == f_t and c_idx == f_idx:
                        aX ^= e_dX
                        aZ ^= e_dZ
                        flgZ ^= e_aZ

                    for step, q in enumerate(qubits):
                        if step == 3:
                            flgZ ^= aZ
                            if fault_kind == "x_flag_mid" and t == f_t and c_idx == f_idx:
                                aX ^= e_dX
                                aZ ^= e_dZ
                                flgZ ^= e_aZ

                        dX[q] ^= aX
                        aZ ^= dZ[q]
                        if fault_kind == "x_cnot" and t == f_t and c_idx == f_idx and step == f_step:
                            dX[q] ^= e_dX
                            dZ[q] ^= e_dZ
                            aX ^= e_aX
                            aZ ^= e_aZ

                    if fault_kind == "x_meas_syn" and t == f_t and c_idx == f_idx:
                        aZ ^= 1
                    if fault_kind == "x_meas_flg" and t == f_t and c_idx == f_idx:
                        flgZ ^= 1
                    sZ_hist[t, c_idx] = aZ
                    fZ_hist[t, c_idx] = flgZ
            else:
                # 最終ラウンド (t = R-1): データ量子ビット直接射影測定（読み出しエラー final_readout も考慮）
                if fault_kind == "final_readout_X":
                    dX[f_idx] ^= 1
                elif fault_kind == "final_readout_Z":
                    dZ[f_idx] ^= 1
                sX_hist[t] = (self.code.H_Z @ dX) % 2
                sZ_hist[t] = (self.code.H_X @ dZ) % 2

        diff_sX = sX_hist.copy()
        diff_sZ = sZ_hist.copy()
        for t in range(R - 1, 0, -1):
            diff_sX[t] ^= diff_sX[t - 1]
            diff_sZ[t] ^= diff_sZ[t - 1]

        def to_mask(arr: np.ndarray) -> int:
            res = 0
            for idx in np.flatnonzero(arr):
                res |= 1 << int(idx)
            return res

        det_X = to_mask(np.concatenate([diff_sX.ravel(), fX_hist[: R - 1].ravel()]))
        det_Z = to_mask(np.concatenate([diff_sZ.ravel(), fZ_hist[: R - 1].ravel()]))
        return det_X, to_mask(dX), det_Z, to_mask(dZ)

    def _build_exact_coupled_dems(self) -> tuple[dict, dict]:
        n, m, R = self.n, self.m, self.R
        n_det = (2 * R - 1) * m

        # (det_mask, data_mask) -> [gate_weight_ratio, meas_weight_ratio]
        mech_X: dict[tuple[int, int], list[float]] = {}
        mech_Z: dict[tuple[int, int], list[float]] = {}

        def reg(dX: int, eX: int, dZ: int, eZ: int, w_gate: float, w_meas: float):
            if dX != 0:
                entry = mech_X.setdefault((dX, eX), [0.0, 0.0])
                entry[0] += w_gate
                entry[1] += w_meas
            if dZ != 0:
                entry = mech_Z.setdefault((dZ, eZ), [0.0, 0.0])
                entry[0] += w_gate
                entry[1] += w_meas

        for t in range(R):
            # アイドル脱分極 (p_gate に比例)
            for q in range(n):
                for p15 in (1, 2, 3):
                    dx, ex, dz, ez = self._simulate_single_fault_both_sectors("idle", t, q, 0, p15)
                    reg(dx, ex, dz, ez, 1.0 / 3.0, 0.0)

            if t < R - 1:
                for c_idx in range(m):
                    # CNOT ゲート故障 (p_gate に比例)
                    for step in range(6):
                        for p15 in range(1, 16):
                            dx, ex, dz, ez = self._simulate_single_fault_both_sectors("z_cnot", t, c_idx, step, p15)
                            reg(dx, ex, dz, ez, 1.0 / 15.0, 0.0)
                    for fk in ("z_flag_init", "z_flag_mid"):
                        for p15 in range(1, 16):
                            dx, ex, dz, ez = self._simulate_single_fault_both_sectors(fk, t, c_idx, 0, p15)
                            reg(dx, ex, dz, ez, 1.0 / 15.0, 0.0)
                    # 補助・フラッグ読み出し反転 (p_meas に比例)
                    for mk in ("z_meas_syn", "z_meas_flg"):
                        dx, ex, dz, ez = self._simulate_single_fault_both_sectors(mk, t, c_idx, 0, 1)
                        reg(dx, ex, dz, ez, 0.0, 1.0)

                    for step in range(6):
                        for p15 in range(1, 16):
                            dx, ex, dz, ez = self._simulate_single_fault_both_sectors("x_cnot", t, c_idx, step, p15)
                            reg(dx, ex, dz, ez, 1.0 / 15.0, 0.0)
                    for fk in ("x_flag_init", "x_flag_mid"):
                        for p15 in range(1, 16):
                            dx, ex, dz, ez = self._simulate_single_fault_both_sectors(fk, t, c_idx, 0, p15)
                            reg(dx, ex, dz, ez, 1.0 / 15.0, 0.0)
                    for mk in ("x_meas_syn", "x_meas_flg"):
                        dx, ex, dz, ez = self._simulate_single_fault_both_sectors(mk, t, c_idx, 0, 1)
                        reg(dx, ex, dz, ez, 0.0, 1.0)
            else:
                # 最終データ量子ビット読み出しエラー (p_meas に比例)
                for q in range(n):
                    dx, ex, dz, ez = self._simulate_single_fault_both_sectors("final_readout_X", t, q, 0, 1)
                    reg(dx, ex, dz, ez, 0.0, 1.0)
                    dx, ex, dz, ez = self._simulate_single_fault_both_sectors("final_readout_Z", t, q, 0, 1)
                    reg(dx, ex, dz, ez, 0.0, 1.0)

        return self._compile_dem_dict(mech_X, n_det), self._compile_dem_dict(mech_Z, n_det)

    def _compile_dem_dict(self, mech_map: dict[tuple[int, int], list[float]], n_det: int) -> dict:
        mechs = [(dm, em, w[0], w[1]) for (dm, em), w in mech_map.items()]
        n_vars = len(mechs)
        H_dem = np.zeros((n_det, n_vars), dtype=np.uint8)
        effect_masks = [0] * n_vars
        gate_ratios = np.zeros(n_vars, dtype=np.float64)
        meas_ratios = np.zeros(n_vars, dtype=np.float64)

        for j, (dm, em, wg, wm) in enumerate(mechs):
            effect_masks[j] = em
            gate_ratios[j] = wg
            meas_ratios[j] = wm
            tmp = dm
            while tmp:
                lsb = tmp & -tmp
                H_dem[lsb.bit_length() - 1, j] = 1
                tmp ^= lsb

        check_idx, var_idx = np.nonzero(H_dem)
        n_edges = len(check_idx)
        ce_list = [np.flatnonzero(check_idx == c) for c in range(n_det)]
        ve_list = [np.flatnonzero(var_idx == v) for v in range(n_vars)]

        max_c_deg = max(len(ce) for ce in ce_list)
        pad_ce = np.full((n_det, max_c_deg), n_edges, dtype=np.int32)
        for i, ce in enumerate(ce_list):
            pad_ce[i, : len(ce)] = ce

        max_v_deg = max(len(ve) for ve in ve_list)
        pad_ve = np.full((n_vars, max_v_deg), n_edges, dtype=np.int32)
        for j, ve in enumerate(ve_list):
            pad_ve[j, : len(ve)] = ve

        return {
            "H": H_dem,
            "n_checks": n_det,
            "n_vars": n_vars,
            "n_edges": n_edges,
            "var_idx": var_idx,
            "pad_ce": pad_ce,
            "pad_ve": pad_ve,
            "col_masks": self.code._cols_to_bitmasks(H_dem),
            "effect_masks": effect_masks,
            "gate_ratios": gate_ratios,
            "meas_ratios": meas_ratios,
        }

    def _decode_dem(self, det_int: int, dem: dict, p_gate: float, p_meas: float) -> int:
        if det_int == 0:
            return 0

        n_checks, n_vars, n_edges = dem["n_checks"], dem["n_vars"], dem["n_edges"]
        pad_ce, pad_ve = dem["pad_ce"], dem["pad_ve"]

        syn_vec = np.array([(det_int >> i) & 1 for i in range(n_checks)], dtype=np.int8)
        syn_sign = 1.0 - 2.0 * syn_vec

        # ゲートエラーと読み出しエラーの非対称確率を合成した厳密事前 LLR
        probs = np.clip(p_gate * dem["gate_ratios"] + p_meas * dem["meas_ratios"], 1e-7, 0.48)
        prior_llr = np.log((1.0 - probs) / probs)

        v2c = np.full(n_edges + 1, 1e9, dtype=np.float64)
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
                corr = 0
                for j in np.flatnonzero(hard_est):
                    corr ^= dem["effect_masks"][int(j)]
                return corr

            v2c[pad_ve] = post_llr[:, None] - c2v_ve
            v2c[n_edges] = 1e9

        # OSD-0 フォールバック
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

        corr = 0
        for ri, pc in enumerate(pivots):
            if rows[ri] & syn_bit:
                corr ^= dem["effect_masks"][int(order[pc])]
        return corr

    def run_asymmetric_circuit(
        self,
        p_gate: float,
        p_meas: float,
        rng: np.random.Generator,
        include_final_readout_noise: bool = True,
    ) -> tuple[bool, bool]:
        """ゲートエラー率 p_gate と読み出しエラー率 p_meas を独立注入してフル回路を実行・復号"""
        n, m, R = self.n, self.m, self.R
        dX = np.zeros(n, dtype=np.uint8)
        dZ = np.zeros(n, dtype=np.uint8)

        sX_hist = np.zeros((R, m), dtype=np.uint8)
        sZ_hist = np.zeros((R, m), dtype=np.uint8)
        fX_hist = np.zeros((R, m), dtype=np.uint8)
        fZ_hist = np.zeros((R, m), dtype=np.uint8)

        def s2q() -> tuple[int, int, int, int]:
            if rng.random() >= p_gate:
                return 0, 0, 0, 0
            c = int(rng.integers(1, 16))
            return (c & 1), ((c >> 1) & 1), ((c >> 2) & 1), ((c >> 3) & 1)

        for t in range(R):
            r_idle = rng.random(n)
            for q in range(n):
                rv = r_idle[q]
                if rv < p_gate / 3.0:
                    dX[q] ^= 1
                elif rv < 2.0 * p_gate / 3.0:
                    dZ[q] ^= 1
                elif rv < p_gate:
                    dX[q] ^= 1
                    dZ[q] ^= 1

            if t < R - 1:
                for c_idx, qubits in enumerate(self.hz_checks):
                    aX, aZ, flgX = 0, 0, 0
                    edX, edZ, eaX, _ = s2q()
                    aX ^= edX
                    aZ ^= edZ
                    flgX ^= eaX
                    for step, q in enumerate(qubits):
                        if step == 3:
                            flgX ^= aX
                            edX, edZ, eaX, _ = s2q()
                            aX ^= edX
                            aZ ^= edZ
                            flgX ^= eaX
                        aX ^= dX[q]
                        dZ[q] ^= aZ
                        edX, edZ, eaX, eaZ = s2q()
                        dX[q] ^= edX
                        dZ[q] ^= edZ
                        aX ^= eaX
                        aZ ^= eaZ
                    if rng.random() < p_meas:
                        aX ^= 1
                    if rng.random() < p_meas:
                        flgX ^= 1
                    sX_hist[t, c_idx] = aX
                    fX_hist[t, c_idx] = flgX

                for c_idx, qubits in enumerate(self.hx_checks):
                    aX, aZ, flgZ = 0, 0, 0
                    edX, edZ, _, eaZ = s2q()
                    aX ^= edX
                    aZ ^= edZ
                    flgZ ^= eaZ
                    for step, q in enumerate(qubits):
                        if step == 3:
                            flgZ ^= aZ
                            edX, edZ, _, eaZ = s2q()
                            aX ^= edX
                            aZ ^= edZ
                            flgZ ^= eaZ
                        dX[q] ^= aX
                        aZ ^= dZ[q]
                        edX, edZ, eaX, eaZ = s2q()
                        dX[q] ^= edX
                        dZ[q] ^= edZ
                        aX ^= eaX
                        aZ ^= eaZ
                    if rng.random() < p_meas:
                        aZ ^= 1
                    if rng.random() < p_meas:
                        flgZ ^= 1
                    sZ_hist[t, c_idx] = aZ
                    fZ_hist[t, c_idx] = flgZ
            else:
                # 最終データ読み出しエラーの注入（X, Z 独立に確率 p_meas で反転）
                if include_final_readout_noise and p_meas > 0:
                    dX ^= (rng.random(n) < p_meas).astype(np.uint8)
                    dZ ^= (rng.random(n) < p_meas).astype(np.uint8)
                sX_hist[t] = (self.code.H_Z @ dX) % 2
                sZ_hist[t] = (self.code.H_X @ dZ) % 2

        diff_sX = sX_hist.copy()
        diff_sZ = sZ_hist.copy()
        for t in range(R - 1, 0, -1):
            diff_sX[t] ^= diff_sX[t - 1]
            diff_sZ[t] ^= diff_sZ[t - 1]

        def to_mask(arr: np.ndarray) -> int:
            res = 0
            for idx in np.flatnonzero(arr):
                res |= 1 << int(idx)
            return res

        det_X = to_mask(np.concatenate([diff_sX.ravel(), fX_hist[: R - 1].ravel()]))
        det_Z = to_mask(np.concatenate([diff_sZ.ravel(), fZ_hist[: R - 1].ravel()]))

        corr_X = self._decode_dem(det_X, self.dem_X, p_gate=p_gate, p_meas=p_meas)
        corr_Z = self._decode_dem(det_Z, self.dem_Z, p_gate=p_gate, p_meas=p_meas)

        ok_X = self.code.is_logical_error_free(to_mask(dX) ^ corr_X, self.code.L_Z_row_masks)
        ok_Z = self.code.is_logical_error_free(to_mask(dZ) ^ corr_Z, self.code.L_X_row_masks)
        return ok_X, ok_Z

# ==============================================================================
# 読み出しボトルネック（p_gate << p_meas）実測ベンチマーク
# ==============================================================================
if __name__ == "__main__":
    base_qcecc = QuantumCECC_BP_OSD(lift_size=48, bp_max_iter=35, bp_alpha=0.75)

    for rounds in [3, 5]:
        t0 = time.perf_counter()
        sim = AsymmetricQuantumCircuitDEM(base_qcecc, num_rounds=rounds)
        dt_init = time.perf_counter() - t0

        print("=" * 86)
        print(f"【非対称ノイズ検証：読み出しボトルネック環境】 [[{base_qcecc.n_qubits}, {base_qcecc.k_logical}, {base_qcecc.est_distance}]] (L=48, {rounds}ラウンド)")
        print("=" * 86)
        print(f"  ・DEM 規模 (Detectors × Faults) : {sim.dem_X['n_checks']} × {sim.dem_X['n_vars']} | 初期化: {dt_init:.2f} 秒")

        rng = np.random.default_rng(2026)
        trials = 1000

        scenarios = [
            (0.000, 0.010, "読み出しのみボトルネック (p_gate=0.0%, p_meas=1.0%)"),
            (0.001, 0.010, "実機典型・読み出し偏重   (p_gate=0.1%, p_meas=1.0%)"),
            (0.001, 0.020, "過酷読み出しエラー環境   (p_gate=0.1%, p_meas=2.0%)"),
        ]

        for p_g, p_m, desc in scenarios:
            t_s = time.perf_counter()
            ok_cnt = 0
            for _ in range(trials):
                ox, oz = sim.run_asymmetric_circuit(p_g, p_m, rng, include_final_readout_noise=True)
                if ox and oz:
                    ok_cnt += 1
            err_rate = (trials - ok_cnt) / trials * 100
            print(
                f"  -> {desc}: "f"保持率 = {ok_cnt}/{trials} ({ok_cnt/trials*100:.2f}%) | 論理エラー率 = {err_rate:.2f}% | 時間: {time.perf_counter()-t_s:.2f} 秒"
            )
            print()
