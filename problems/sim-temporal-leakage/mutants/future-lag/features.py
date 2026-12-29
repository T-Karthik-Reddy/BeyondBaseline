import pandas as pd

FEATURE_COLS = [
    "demand",
    "temp",
    "is_promo",
    "demand_lag_1",
    "demand_next_peek",
    "demand_roll_mean_5",
    "demand_diff_1",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    out["demand_lag_1"] = out["demand"].shift(1).fillna(out["demand"])
    # MUTANT (future-lag): negative shift leaks next-hour demand!
    out["demand_next_peek"] = out["demand"].shift(-1).fillna(out["demand"])

    out["demand_roll_mean_5"] = (
        out["demand"].rolling(window=5, min_periods=1, center=False).mean()
    )
    out["demand_diff_1"] = out["demand"] - out["demand_lag_1"]
    return out
