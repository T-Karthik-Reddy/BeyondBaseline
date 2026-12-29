import pandas as pd

FEATURE_COLS = [
    "demand",
    "temp",
    "is_promo",
    "demand_lag_1",
    "demand_lag_2",
    "demand_roll_mean_5",
    "demand_diff_1",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    # Strictly causal lags: fill leading NaNs with present/past values only (no .bfill!)
    out["demand_lag_1"] = out["demand"].shift(1).fillna(out["demand"])
    out["demand_lag_2"] = out["demand"].shift(2).fillna(out["demand_lag_1"])

    # Strictly causal rolling mean (center=False)
    out["demand_roll_mean_5"] = (
        out["demand"].rolling(window=5, min_periods=1, center=False).mean()
    )
    out["demand_diff_1"] = out["demand"] - out["demand_lag_1"]
    return out
