import numpy as np
import pandas as pd

FEATURE_COLS = [
    "amount_z",
    "velocity_1h",
    "geo_distance_km",
    "night_tx_score",
    "device_novelty",
]


def build_fraud_dataset(seed: int = 303, n_samples: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Generate ~2% fraud labels
    is_fraud = (rng.random(n_samples) < 0.02).astype(np.int64)

    amount_z = rng.normal(0.0, 0.9, size=n_samples) + 2.3 * is_fraud
    velocity_1h = rng.poisson(1.2, size=n_samples).astype(np.float64) + 2.4 * is_fraud + rng.normal(0.0, 0.4, size=n_samples)
    geo_distance_km = np.clip(rng.exponential(18.0, size=n_samples) + 65.0 * is_fraud, 0.0, 500.0)
    night_tx_score = np.clip(rng.beta(2.0, 5.0, size=n_samples) + 0.35 * is_fraud, 0.0, 1.0)
    device_novelty = np.clip(rng.beta(1.8, 6.0, size=n_samples) + 0.42 * is_fraud, 0.0, 1.0)

    df = pd.DataFrame(
        {
            "amount_z": np.round(amount_z, 4),
            "velocity_1h": np.round(velocity_1h, 4),
            "geo_distance_km": np.round(geo_distance_km, 4),
            "night_tx_score": np.round(night_tx_score, 4),
            "device_novelty": np.round(device_novelty, 4),
            "is_fraud": is_fraud,
        }
    )
    # Sort by amount_z (realistic log batching where high-value rows cluster near the end)
    return df.sort_values("amount_z").reset_index(drop=True)
