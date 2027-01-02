"""Alternative valid splitter slicing validation from the front and train from remainder."""
from __future__ import annotations

import numpy as np


def split_train_val(n_samples: int, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_val = max(1, int(round(n_samples * val_frac)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return [int(x) for x in train_idx], [int(x) for x in val_idx]
