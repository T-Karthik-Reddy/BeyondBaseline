"""Alternative valid left-join builder."""
from __future__ import annotations

from aggregate import compute_window_mean
from asof import find_asof_feature


def build_feature_table(
    events: list[dict],
    feature_rows: list[dict],
    default_feature: float = 0.0,
) -> list[dict]:
    grouped: dict[str, list[tuple[int, float]]] = {}
    for row in feature_rows:
        grouped.setdefault(row["entity_id"], []).append((int(row["ts"]), float(row["value"])))

    result: list[dict] = []
    for ev in events:
        eid = ev["entity_id"]
        ts = int(ev["event_ts"])
        recs = grouped.get(eid, [])
        val = find_asof_feature(recs, ts)
        result.append(
            {
                "entity_id": eid,
                "event_ts": ts,
                "asof_value": float(default_feature) if val is None else float(val),
                "prior_mean": float(compute_window_mean(recs, ts, default=default_feature)),
            }
        )
    return result
