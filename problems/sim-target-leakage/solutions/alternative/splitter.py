import numpy as np


def split_train_test(df, test_frac: float = 0.25, seed: int = 707):
    groups = df["user_id"].unique()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(groups)
    n_test = max(1, int(round(len(perm) * test_frac)))
    test_users = set(perm[:n_test])
    is_test = df["user_id"].isin(test_users)
    return df.loc[~is_test].reset_index(drop=True), df.loc[is_test].reset_index(drop=True)
