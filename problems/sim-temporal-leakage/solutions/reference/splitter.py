import pandas as pd


def split_train_test(df: pd.DataFrame, test_frac: float = 0.25, seed: int = 101):
    _ = seed
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n_test = max(1, int(len(ordered) * test_frac))
    cut = len(ordered) - n_test
    train_df = ordered.iloc[:cut].reset_index(drop=True)
    test_df = ordered.iloc[cut:].reset_index(drop=True)
    return train_df, test_df
