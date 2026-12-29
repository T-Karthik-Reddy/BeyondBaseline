import numpy as np
import pandas as pd


def build_dataset(seed: int = 101, n_steps: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=n_steps, freq="h")

    temp = 18.0 + 7.0 * np.sin(2.0 * np.pi * np.arange(n_steps) / 24.0) + rng.normal(0.0, 1.2, size=n_steps)
    is_promo = (rng.random(n_steps) < 0.22).astype(int)

    demand = np.zeros(n_steps, dtype=np.float64)
    spike_next_hour = np.zeros(n_steps, dtype=np.int64)
    demand[0] = 52.0

    for t in range(n_steps):
        if t > 0:
            seasonal = 10.0 * np.sin(2.0 * np.pi * t / 24.0)
            prev_dev = demand[t - 1] - (50.0 + 0.015 * (t - 1))
            spike_boost = 18.0 if spike_next_hour[t - 1] == 1 else 0.0
            demand[t] = (
                50.0
                + 0.015 * t
                + seasonal
                + 0.55 * prev_dev
                + 4.5 * is_promo[t]
                + 0.35 * (temp[t] - 18.0)
                + spike_boost
                + rng.normal(0.0, 2.2)
            )
        prev_d = demand[t - 1] if t > 0 else demand[0]
        delta_d = demand[t] - prev_d
        logit = (
            0.14 * (demand[t] - 58.0)
            + 0.18 * delta_d
            + 1.35 * is_promo[t]
            + 0.12 * (temp[t] - 20.0)
            - 0.85
        )
        p_spike = 1.0 / (1.0 + np.exp(-logit))
        spike_next_hour[t] = int(rng.random() < p_spike)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "demand": np.round(demand, 4),
            "temp": np.round(temp, 4),
            "is_promo": is_promo,
            "spike_next_hour": spike_next_hour,
        }
    )
