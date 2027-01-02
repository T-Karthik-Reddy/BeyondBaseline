from __future__ import annotations

import numpy as np


def expand_key_mask(valid_mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("valid_mask must have shape (B, S)")
    # MUTANT: broadcasts wrong axis (query axis instead of key axis)
    return mask[:, :, None]
