from __future__ import annotations

import numpy as np


def oof_target_encode(
    categories: list[str],
    targets: np.ndarray,
    folds: np.ndarray,
    smoothing: float = 0.0,
) -> np.ndarray:
    y = np.asarray(targets, dtype=np.float64)
    n = len(categories)
    out = np.zeros(n, dtype=np.float64)
    # MUTANT: leaks validation rows into global and category means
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
