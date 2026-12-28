import numpy as np
import pandas as pd


def split_train_test(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    seed: int = 707,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition dataset into train and test DataFrames."""
    rng = np.random.default_rng(seed)
    # BUG: Shuffling individual rows leaks duplicate user_ids across splits!
    idx = rng.permutation(len(df))
    cut = int(round(len(df) * (1.0 - test_frac)))
    train_df = df.iloc[idx[:cut]].reset_index(drop=True)
    test_df = df.iloc[idx[cut:]].reset_index(drop=True)
    return train_df, test_df
