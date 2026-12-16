import os
import pickle
import time
import numpy as np

from cecc_quantum_qldpc_v3 import QuantumCECC_BP_OSD
from cecc_quantum_asymmetric_dem import AsymmetricQuantumCircuitDEM

class FastLargeScaleAsymmetricDEM(AsymmetricQuantumCircuitDEM):
    """
    【大規模スケール L=168 ([[336, 4, 80]], 1,008 Qubits) 対応 高速非対称 DEM 検証器】
    - 構築済み DEM グラフをローカルキャッシュに保存し、2回目以降の起動を 0.1秒未満に短縮
    - 符号距離 d=80 に最適化された Min-Sum BP パラメータ (iter=45, alpha=0.72) を使用
    """

    def __init__(self, lift_size: int = 168, num_rounds: int = 3, cache_file: str | None = None):
        self.cache_file = cache_file or f".cecc_asym_dem_L{lift_size}_R{num_rounds}.cache"
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                cached = pickle.load(f)
            self.code = cached["code"]
            self.R = cached["R"]
            self.n = cached["n"]
            self.m = cached["m"]
            self.hz_checks = cached["hz_checks"]
            self.hx_checks = cached["hx_checks"]
            self.dem_X = cached["dem_X"]
            self.dem_Z = cached["dem_Z"]
        else:
            base_code = QuantumCECC_BP_OSD(lift_size=lift_size, bp_max_iter=45, bp_alpha=0.72)
            super().__init__(base_code, num_rounds=num_rounds)
            with open(self.cache_file, "wb") as f:
                pickle.dump(
                    {
                        "code": self.code,
                        "R": self.R,
                        "n": self.n,
                        "m": self.m,
                        "hz_checks": self.hz_checks,
                        "hx_checks": self.hx_checks,
                        "dem_X": self.dem_X,
                        "dem_Z": self.dem_Z,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

if __name__ == "__main__":
    t0 = time.perf_counter()
    # まずは実機最適スイートスポットである R=3 ラウンドで L=168 ([[336, 4, 80]]) を検証
    sim = FastLargeScaleAsymmetricDEM(lift_size=168, num_rounds=3)
    dt_init = time.perf_counter() - t0

    print("=" * 90)
    print(f"【大規模スケール非対称ノイズ検証】 [[{sim.code.n_qubits}, {sim.code.k_logical}, {sim.code.est_distance}]] (L=168, 総1,008 Qubits, {sim.R}ラウンド)")
    print("=" * 90)
    print(f"  ・DEM 規模 (Detectors × Faults) : {sim.dem_X['n_checks']} × {sim.dem_X['n_vars']} | 準備時間: {dt_init:.2f} 秒")

    rng = np.random.default_rng(2026)
    trials = 500  # 336データ量子ビット × 500試行 = 延べ 168,000 Qubit-shots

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
            f"  -> {desc}: "
            f"保持率 = {ok_cnt}/{trials} ({ok_cnt/trials*100:.2f}%) | 論理エラー率 = {err_rate:.2f}% | 時間: {time.perf_counter()-t_s:.2f} 秒"
        )
    print()
