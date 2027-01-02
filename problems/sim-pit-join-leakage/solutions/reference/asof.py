"""Point-in-time feature lookup helper (fixed)."""
from __future__ import annotations


def find_asof_feature(entity_features: list[tuple[int, float]], event_ts: int) -> float | None:
    """Return the feature value for the most recent record with feat_ts <= event_ts."""
    past = [(ts, val) for ts, val in entity_features if ts <= event_ts]
    if not past:
        return None
    past.sort(key=lambda item: item[0])
    return float(past[-1][1])
