# The Feature Join From Tomorrow

A feature store pipeline builds training rows by joining prediction events with historical entity features and rolling entity averages. In offline evaluation, the model looks extraordinary—its ROC AUC jumped by 14 points overnight. After launch, online performance collapses and every brand-new user disappears from the scoring table.

## Your Repository

- `asof.py` — `find_asof_feature(entity_features, event_ts)` retrieves the feature value at prediction time.
- `aggregate.py` — `compute_window_mean(records, cutoff_ts, default)` computes a rolling historical mean prior to the event.
- `joiner.py` — `build_feature_table(events, feature_rows, default_feature)` joins events to their features.
- `test_diagnosis.py` — currently contains a smoke test that only passes because every feature precedes the single event timestamp and every entity is matched.

## Your Task

1. Identify the **three real bugs** (and ignore the two distractors in `diagnosis_items`).
2. Add assertions to `run_diagnosis()` in `test_diagnosis.py` that pass on the fixed repo and fail on each single-bug mutant.
3. Patch `asof.py`, `aggregate.py`, and `joiner.py` so that:
   - Point-in-time lookups select the latest record with `feat_ts <= event_ts`.
   - Windowed averages aggregate strictly over records with `ts < cutoff_ts`, falling back to `default` when none exist.
   - Events with no matching entity (or no prior history) are retained via a left join using `default_feature`.
