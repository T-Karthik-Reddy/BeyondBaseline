"""Diagnosis tests proving each of the three point-in-time join bugs."""
from joiner import build_feature_table


def run_diagnosis():
    # 1. Point-in-time lookup must ignore future timestamps and pick latest ts <= event_ts.
    events = [{"entity_id": "u1", "event_ts": 100}]
    features = [
        {"entity_id": "u1", "ts": 60, "value": 2.0},
        {"entity_id": "u1", "ts": 100, "value": 4.0},
        {"entity_id": "u1", "ts": 140, "value": 999.0},
    ]
    rows = build_feature_table(events, features, default_feature=-1.0)
    assert rows[0]["asof_value"] == 4.0, f"expected asof 4.0, got {rows[0]['asof_value']}"

    # 2. Prior aggregate must be strictly before cutoff_ts (excluding ts == 100 and ts == 140).
    assert rows[0]["prior_mean"] == 2.0, f"expected prior_mean 2.0, got {rows[0]['prior_mean']}"

    # 3. Unmatched entities must be preserved via left-join with default_feature.
    events_cold = [
        {"entity_id": "u1", "event_ts": 100},
        {"entity_id": "cold_user", "event_ts": 100},
    ]
    rows_cold = build_feature_table(events_cold, features, default_feature=-1.0)
    assert len(rows_cold) == 2, f"expected 2 rows (left join), got {len(rows_cold)}"
    cold = [r for r in rows_cold if r["entity_id"] == "cold_user"][0]
    assert cold["asof_value"] == -1.0, f"expected default asof -1.0, got {cold['asof_value']}"
    assert cold["prior_mean"] == -1.0, f"expected default prior_mean -1.0, got {cold['prior_mean']}"


if __name__ == "__main__":
    run_diagnosis()
