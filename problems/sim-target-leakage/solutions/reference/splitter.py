import numpy as np
import pandas as pd


def split_train_test(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    seed: int = 707,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-aware split keeping every user_id strictly in train OR test."""
    rng = np.random.default_rng(seed)
    unique_users = np.sort(df["user_id"].unique())
    shuffled = rng.permutation(unique_users)
    n_test = max(1, int(round(len(unique_users) * test_frac)))
    test_users = set(shuffled[:n_test])
    is_test = df["user_id"].isin(test_users)
    train_df = df.loc[~is_test].reset_index(drop=True)
    test_df = df.loc[is_test].reset_index(drop=True)
    return train_df, test_df
