import numpy as np
import pandas as pd


def split_data(df: pd.DataFrame, seed: int = 303):
    rng = np.random.default_rng(seed)
    pos_idx = df.index[df["is_fraud"] == 1].to_numpy().copy()
    neg_idx = df.index[df["is_fraud"] == 0].to_numpy().copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    def _slice(arr):
        n = len(arr)
        c1 = int(0.6 * n)
        c2 = int(0.8 * n)
        return arr[:c1], arr[c1:c2], arr[c2:]

    p_tr, p_va, p_te = _slice(pos_idx)
    n_tr, n_va, n_te = _slice(neg_idx)

    train_idx = np.concatenate([p_tr, n_tr])
    val_idx = np.concatenate([p_va, n_va])
    test_idx = np.concatenate([p_te, n_te])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )
