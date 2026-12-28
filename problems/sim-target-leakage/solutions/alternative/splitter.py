import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def split_train_test(df, test_frac: float = 0.25, seed: int = 707):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df["user_id"]))
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
