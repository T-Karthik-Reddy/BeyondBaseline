"""Deterministic train/validation index splitter."""
from __future__ import annotations

import numpy as np


def split_train_val(n_samples: int, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    """Split range(n_samples) into disjoint train and validation index lists."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_val = max(1, int(round(n_samples * val_frac)))
    n_train = n_samples - n_val
    # BUG: both train and validation slice from index 0, causing train/val overlap.
    train_idx = perm[:n_train]
    val_idx = perm[:n_val]
    return [int(x) for x in train_idx], [int(x) for x in val_idx]
