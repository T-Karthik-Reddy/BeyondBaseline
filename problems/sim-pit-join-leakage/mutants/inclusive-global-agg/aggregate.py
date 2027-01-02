"""Windowed feature aggregation helper (mutant: inclusive-global-agg)."""
from __future__ import annotations

import numpy as np


def compute_window_mean(records: list[tuple[int, float]], cutoff_ts: int, default: float = 0.0) -> float:
    if not records:
        return float(default)
    vals = [float(val) for _ts, val in records]
    return float(np.mean(vals))
