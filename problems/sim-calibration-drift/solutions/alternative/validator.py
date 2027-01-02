"""Alternative valid temperature validator using numpy.isfinite."""
from __future__ import annotations

import numpy as np


def validate_temperature(temperature: float) -> float:
    t = float(temperature)
    if not np.isfinite(t) or not (t > 0.0):
        raise ValueError(f"invalid temperature: {temperature!r}")
    return t
