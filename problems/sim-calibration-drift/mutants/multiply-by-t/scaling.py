"""Temperature scaling helper (mutant: multiply-by-t)."""
from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    arr = np.asarray(logits, dtype=float)
    return arr * float(temperature)
