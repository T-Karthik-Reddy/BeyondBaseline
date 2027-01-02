"""Temperature parameter validator (fixed)."""
from __future__ import annotations

import math


def validate_temperature(temperature: float) -> float:
    """Validate that temperature is a finite strictly positive float."""
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    return t
