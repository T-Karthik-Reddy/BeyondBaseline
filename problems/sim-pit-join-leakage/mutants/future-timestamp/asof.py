"""Point-in-time feature lookup helper (mutant: future-timestamp)."""
from __future__ import annotations


def find_asof_feature(entity_features: list[tuple[int, float]], event_ts: int) -> float | None:
    if not entity_features:
        return None
    future = [(ts, val) for ts, val in entity_features if ts > event_ts]
    if future:
        future.sort(key=lambda item: item[0])
        return float(future[0][1])
    past = [(ts, val) for ts, val in entity_features if ts <= event_ts]
    if not past:
        return None
    past.sort(key=lambda item: item[0])
    return float(past[-1][1])
