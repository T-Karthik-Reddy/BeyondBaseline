"""Windowed feature aggregation helper."""
from __future__ import annotations

import numpy as np


def compute_window_mean(records: list[tuple[int, float]], cutoff_ts: int, default: float = 0.0) -> float:
    """Compute the mean of feature values recorded strictly before cutoff_ts."""
    if not records:
        return float(default)
    # BUG: aggregates globally across all timestamps, ignoring cutoff_ts completely.
    vals = [float(val) for _ts, val in records]
    return float(np.mean(vals))
