from __future__ import annotations

import numpy as np


def oof_target_encode(
    categories: list[str],
    targets: np.ndarray,
    folds: np.ndarray,
    smoothing: float = 0.0,
) -> np.ndarray:
    y = np.asarray(targets, dtype=np.float64)
    f_arr = np.asarray(folds)
    n = len(categories)
    out = np.empty(n, dtype=np.float64)

    total_sum = float(np.sum(y))
    total_cnt = n
    cat_sum: dict[str, float] = {}
    cat_cnt: dict[str, int] = {}
    for c, val in zip(categories, y):
        cat_sum[c] = cat_sum.get(c, 0.0) + float(val)
        cat_cnt[c] = cat_cnt.get(c, 0) + 1

    for fold in np.unique(f_arr):
        val_idx = np.flatnonzero(f_arr == fold)
        f_sum = float(np.sum(y[val_idx]))
        f_cnt = len(val_idx)
        g_mean = (total_sum - f_sum) / (total_cnt - f_cnt) if total_cnt > f_cnt else 0.0

        val_cat_sum: dict[str, float] = {}
        val_cat_cnt: dict[str, int] = {}
        for i in val_idx:
            c = categories[int(i)]
            val_cat_sum[c] = val_cat_sum.get(c, 0.0) + float(y[int(i)])
            val_cat_cnt[c] = val_cat_cnt.get(c, 0) + 1

        for i in val_idx:
            c = categories[int(i)]
            tr_cnt = cat_cnt[c] - val_cat_cnt[c]
            if tr_cnt == 0:
                out[int(i)] = g_mean
            else:
                tr_sum = cat_sum[c] - val_cat_sum[c]
                out[int(i)] = (tr_sum + smoothing * g_mean) / (tr_cnt + smoothing)
    return out
