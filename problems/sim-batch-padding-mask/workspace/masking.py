from __future__ import annotations

import numpy as np


def expand_key_mask(valid_mask: np.ndarray) -> np.ndarray:
    """Expand valid_mask of shape (B, S) into a broadcastable key-padding mask (B, 1, S).

    True means a valid key token; False means a padded key token.
    """
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("valid_mask must have shape (B, S)")
    # BUG 3: broadcasts along the query axis (B, S, 1) instead of the key axis (B, 1, S).
    return mask[:, :, None]
