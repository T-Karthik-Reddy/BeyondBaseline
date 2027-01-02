from __future__ import annotations

import numpy as np


def masked_mean_pool(hidden: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute mean over valid tokens for each sequence in the batch.

    Args:
        hidden: float array of shape (B, S, D)
        valid_mask: bool array of shape (B, S)
    Returns:
        pooled: float array of shape (B, D)
    """
    mask = np.asarray(valid_mask, dtype=np.float64)[:, :, None]
    summed = np.sum(hidden * mask, axis=1)
    # BUG 2: divides by total padded sequence length S instead of valid token count.
    seq_len = hidden.shape[1]
    return summed / seq_len
