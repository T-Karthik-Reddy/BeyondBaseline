import pandas as pd


def split_train_test(df: pd.DataFrame, test_frac: float = 0.25, seed: int = 101):
    _ = seed
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    cutoff_ts = ordered["timestamp"].quantile(1.0 - test_frac)
    train_df = ordered[ordered["timestamp"] <= cutoff_ts].reset_index(drop=True)
    test_df = ordered[ordered["timestamp"] > cutoff_ts].reset_index(drop=True)
    if len(test_df) == 0:
        train_df = ordered.iloc[:-1].reset_index(drop=True)
        test_df = ordered.iloc[-1:].reset_index(drop=True)
    return train_df, test_df
