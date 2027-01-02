from __future__ import annotations

import numpy as np


def masked_mean_pool(hidden: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(valid_mask, dtype=np.float64)
    out = np.zeros((hidden.shape[0], hidden.shape[2]), dtype=np.float64)
    for b in range(hidden.shape[0]):
        valid = hidden[b, mask[b] > 0.5]
        if valid.shape[0] > 0:
            out[b] = valid.mean(axis=0)
    return out
