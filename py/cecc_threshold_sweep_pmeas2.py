import time
import numpy as np

from cecc_quantum_asymmetric_L168 import FastLargeScaleAsymmetricDEM

def run_gate_threshold_sweep():
    p_meas_fixed = 0.020  # 読み出しエラー率を 2.0% に固定
    p_gate_list = [0.001, 0.002, 0.003, 0.004, 0.005]
    trials = 300  # 探索速度と統計精度のバランスが良い試行数

    print("=" * 94)
    print(f"【条件付きしきい値境界探索】 読み出しエラー p_meas = {p_meas_fixed*100:.1f}% 固定 / ゲートエラー p_gate スイープ")
    print("=" * 94)

    # 1. L = 48 ([[96, 4, 22]]) と L = 168 ([[336, 4, 80]]) の両方をキャッシュ経由でロード
    t0 = time.perf_counter()
    sim_48 = FastLargeScaleAsymmetricDEM(lift_size=48, num_rounds=3)
    sim_168 = FastLargeScaleAsymmetricDEM(lift_size=168, num_rounds=3)
    print(f"[DEM ロード完了] 所要時間: {time.perf_counter() - t0:.2f} 秒 (キャッシュ活用)")
    print("-" * 94)
    print(f"{'p_gate':>8} | {'p_meas':>8} | {'L=48 [[96,4,22]] 保持率':>24} | {'L=168 [[336,4,80]] 保持率':>26} | {'スケーリング判定':<16}")
    print("-" * 94)

    for p_g in p_gate_list:
        t_step = time.perf_counter()

        # L = 48 評価
        rng_48 = np.random.default_rng(2026 + int(p_g * 100000))
        ok_48 = 0
        for _ in range(trials):
            ox, oz = sim_48.run_asymmetric_circuit(p_g, p_meas_fixed, rng_48, include_final_readout_noise=True)
            if ox and oz:
                ok_48 += 1
        rate_48 = ok_48 / trials * 100.0

        # L = 168 評価
        rng_168 = np.random.default_rng(7777 + int(p_g * 100000))
        ok_168 = 0
        for _ in range(trials):
            ox, oz = sim_168.run_asymmetric_circuit(p_g, p_meas_fixed, rng_168, include_final_readout_noise=True)
            if ox and oz:
                ok_168 += 1
        rate_168 = ok_168 / trials * 100.0

        if rate_168 > rate_48:
            verdict = "PASS (拡大で改善)"
        elif rate_168 == rate_48 and rate_168 == 100.0:
            verdict = "PASS (双方100%)"
        else:
            verdict = "CROSS (しきい値超過)"

        dt = time.perf_counter() - t_step
        print(
            f"{p_g*100:7.2f}% | {p_meas_fixed*100:7.2f}% | "
            f"{ok_48:3d}/{trials} ({rate_48:6.2f}%)       | "
            f"{ok_168:3d}/{trials} ({rate_168:6.2f}%)         | "
            f"{verdict} ({dt:.1f}s)"
        )

    print("=" * 94)

if __name__ == "__main__":
    run_gate_threshold_sweep()
