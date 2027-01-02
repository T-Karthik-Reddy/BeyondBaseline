from __future__ import annotations

import numpy as np


def masked_mean_pool(hidden: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(valid_mask, dtype=np.float64)[:, :, None]
    summed = np.sum(hidden * mask, axis=1)
    counts = np.maximum(np.sum(mask, axis=1), 1.0)
    return summed / counts
