"""Alternative valid point-in-time feature lookup using bisect."""
from __future__ import annotations

from bisect import bisect_right


def find_asof_feature(entity_features: list[tuple[int, float]], event_ts: int) -> float | None:
    if not entity_features:
        return None
    ordered = sorted(entity_features, key=lambda item: item[0])
    timestamps = [ts for ts, _ in ordered]
    idx = bisect_right(timestamps, event_ts) - 1
    if idx < 0:
        return None
    return float(ordered[idx][1])
