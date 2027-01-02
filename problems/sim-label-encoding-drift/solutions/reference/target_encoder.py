from __future__ import annotations

import numpy as np


def oof_target_encode(
    categories: list[str],
    targets: np.ndarray,
    folds: np.ndarray,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Compute leak-free out-of-fold target encoding for each row."""
    y = np.asarray(targets, dtype=np.float64)
    f_arr = np.asarray(folds)
    n = len(categories)
    out = np.zeros(n, dtype=np.float64)

    for fold in np.unique(f_arr):
        val_mask = f_arr == fold
        tr_mask = ~val_mask
        tr_y = y[tr_mask]
        global_mean = float(np.mean(tr_y)) if tr_y.size > 0 else 0.0
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for i in np.flatnonzero(tr_mask):
            cat = categories[int(i)]
            sums[cat] = sums.get(cat, 0.0) + float(y[int(i)])
            counts[cat] = counts.get(cat, 0) + 1
        for i in np.flatnonzero(val_mask):
            cat = categories[int(i)]
            c = counts.get(cat, 0)
            if c == 0:
                out[int(i)] = global_mean
            else:
                s = sums[cat]
                out[int(i)] = (s + smoothing * global_mean) / (c + smoothing)
    return out
