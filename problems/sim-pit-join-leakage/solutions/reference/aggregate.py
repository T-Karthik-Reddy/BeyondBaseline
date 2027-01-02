"""Windowed feature aggregation helper (fixed)."""
from __future__ import annotations

import numpy as np


def compute_window_mean(records: list[tuple[int, float]], cutoff_ts: int, default: float = 0.0) -> float:
    """Compute the mean of feature values recorded strictly before cutoff_ts."""
    vals = [float(val) for ts, val in records if ts < cutoff_ts]
    if not vals:
        return float(default)
    return float(np.mean(vals))
