from __future__ import annotations

import numpy as np


def oof_target_encode(
    categories: list[str],
    targets: np.ndarray,
    folds: np.ndarray,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Compute leak-free out-of-fold target encoding for each row.

    For row i in fold f, its encoded value must be computed strictly from rows
    with fold != f (falling back to the out-of-fold global mean if category is unseen
    in the training folds).
    """
    y = np.asarray(targets, dtype=np.float64)
    f_arr = np.asarray(folds)
    n = len(categories)
    out = np.zeros(n, dtype=np.float64)

    # BUG 3: computes category means over ALL rows including the validation fold itself.
    global_mean = float(np.mean(y))
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for cat, val in zip(categories, y):
        sums[cat] = sums.get(cat, 0.0) + float(val)
        counts[cat] = counts.get(cat, 0) + 1

    for i, cat in enumerate(categories):
        c = counts[cat]
        s = sums[cat]
        out[i] = (s + smoothing * global_mean) / (c + smoothing) if c > 0 else global_mean
    return out
