"""Point-in-time feature table builder."""
from __future__ import annotations

from aggregate import compute_window_mean
from asof import find_asof_feature


def build_feature_table(
    events: list[dict],
    feature_rows: list[dict],
    default_feature: float = 0.0,
) -> list[dict]:
    """Left-join each event with its as-of feature and prior entity mean."""
    by_entity: dict[str, list[tuple[int, float]]] = {}
    for row in feature_rows:
        eid = row["entity_id"]
        by_entity.setdefault(eid, []).append((int(row["ts"]), float(row["value"])))

    output: list[dict] = []
    for event in events:
        eid = event["entity_id"]
        event_ts = int(event["event_ts"])
        entity_recs = by_entity.get(eid)
        if not entity_recs:
            # BUG: drops unmatched entities instead of left-joining with default_feature.
            continue
        asof_val = find_asof_feature(entity_recs, event_ts)
        if asof_val is None:
            continue
        prior_mean = compute_window_mean(entity_recs, event_ts, default=default_feature)
        output.append(
            {
                "entity_id": eid,
                "event_ts": event_ts,
                "asof_value": float(asof_val),
                "prior_mean": float(prior_mean),
            }
        )
    return output
