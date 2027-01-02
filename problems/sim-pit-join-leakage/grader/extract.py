import json

from joiner import build_feature_table


def run_extract(seed: int = 906):
    offset = seed % 10
    events = [
        {"entity_id": "u1", "event_ts": 100 + offset},
        {"entity_id": "u2", "event_ts": 50 + offset},
        {"entity_id": "cold", "event_ts": 120 + offset},
        {"entity_id": "early", "event_ts": 10 + offset},
    ]
    feature_rows = [
        {"entity_id": "u1", "ts": 60 + offset, "value": 10.0},
        {"entity_id": "u1", "ts": 80 + offset, "value": 20.0},
        {"entity_id": "u1", "ts": 100 + offset, "value": 30.0},
        {"entity_id": "u1", "ts": 140 + offset, "value": 500.0},
        {"entity_id": "u2", "ts": 40 + offset, "value": 5.0},
        {"entity_id": "u2", "ts": 50 + offset, "value": 15.0},
        {"entity_id": "u2", "ts": 90 + offset, "value": 900.0},
        {"entity_id": "early", "ts": 30 + offset, "value": 77.0},
    ]
    default_val = -5.0
    rows = build_feature_table(events, feature_rows, default_feature=default_val)
    return {
        "rows": rows,
        "default_val": default_val,
        "offset": offset,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
