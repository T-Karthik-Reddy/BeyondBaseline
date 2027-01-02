"""Temperature scaling helper (fixed)."""
from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by temperature T (higher T softens the distribution)."""
    arr = np.asarray(logits, dtype=float)
    return arr / float(temperature)
