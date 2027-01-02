from __future__ import annotations

import numpy as np


def masked_mean_pool(hidden: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(valid_mask, dtype=np.float64)[:, :, None]
    summed = np.sum(hidden * mask, axis=1)
    # MUTANT: divides by padded length S instead of valid token count
    return summed / hidden.shape[1]
