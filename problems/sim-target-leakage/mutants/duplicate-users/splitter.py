import numpy as np
import pandas as pd


def split_train_test(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    seed: int = 707,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mutant 2: Only duplicate-user row split bug remains."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    cut = int(round(len(df) * (1.0 - test_frac)))
    return df.iloc[idx[:cut]].reset_index(drop=True), df.iloc[idx[cut:]].reset_index(drop=True)
