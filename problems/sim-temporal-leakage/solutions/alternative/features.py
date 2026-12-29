import numpy as np
import pandas as pd

FEATURE_COLS = [
    "demand",
    "temp",
    "is_promo",
    "demand_lag_1",
    "demand_lag_2",
    "demand_ewm_5",
    "demand_diff_1",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    vals = out["demand"].to_numpy(dtype=np.float64)

    lag1 = np.empty_like(vals)
    lag1[0] = vals[0]
    lag1[1:] = vals[:-1]

    lag2 = np.empty_like(vals)
    lag2[0] = vals[0]
    lag2[1] = vals[0]
    lag2[2:] = vals[:-2]

    out["demand_lag_1"] = lag1
    out["demand_lag_2"] = lag2
    out["demand_ewm_5"] = out["demand"].ewm(span=5, adjust=False).mean()
    out["demand_diff_1"] = out["demand"] - out["demand_lag_1"]
    return out
