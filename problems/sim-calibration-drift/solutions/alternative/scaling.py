"""Alternative valid temperature scaling using reciprocal multiplication."""
from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.asarray(logits, dtype=float)
    inv_t = 1.0 / float(temperature)
    return arr * inv_t
