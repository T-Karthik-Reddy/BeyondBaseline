"""Alternative valid windowed aggregate using explicit running sum."""
from __future__ import annotations


def compute_window_mean(records: list[tuple[int, float]], cutoff_ts: int, default: float = 0.0) -> float:
    total = 0.0
    count = 0
    for ts, val in records:
        if ts < cutoff_ts:
            total += float(val)
            count += 1
    if count == 0:
        return float(default)
    return total / count
