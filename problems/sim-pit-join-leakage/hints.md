# Hints

1. **Future leakage in `asof.py`**: What happens when an entity has feature rows at `ts = 60`, `ts = 100`, and `ts = 140` for an event at `event_ts = 100`? Check which branch runs first.
2. **Boundary and global leak in `aggregate.py`**: Does `compute_window_mean` filter records by `cutoff_ts` at all? Check whether records at `ts == cutoff_ts` should be included or excluded when computing a *strictly prior* mean.
3. **Missing entities in `joiner.py`**: Trace what happens when an event belongs to a cold-start entity absent from `feature_rows`, or an entity whose only feature rows occur after `event_ts`.
