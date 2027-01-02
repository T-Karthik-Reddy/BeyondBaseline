"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
from joiner import build_feature_table


def run_diagnosis():
    # Smoke check where every entity exists before and only before event_ts.
    events = [{"entity_id": "u1", "event_ts": 100}]
    features = [{"entity_id": "u1", "ts": 50, "value": 10.0}]
    rows = build_feature_table(events, features, default_feature=0.0)
    assert len(rows) == 1
    assert rows[0]["asof_value"] == 10.0
    assert rows[0]["prior_mean"] == 10.0


if __name__ == "__main__":
    run_diagnosis()
