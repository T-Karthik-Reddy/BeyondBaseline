# Editorial: The Feature Join From Tomorrow

## Root Causes

This incident combines three classic temporal data-engineering defects that routinely inflate offline ML metrics while breaking production inference:

1. **Future-timestamp leakage (`asof.py`)**: `find_asof_feature` checked for records with `ts > event_ts` before looking in the past, returning the *earliest future* feature value whenever one existed. Offline, the table contains post-event rows so the lookup leaks future outcomes directly into training features. Online, those future rows do not exist yet, so the model sees a completely different distribution.
2. **Unfiltered global aggregate (`aggregate.py`)**: `compute_window_mean` ignored `cutoff_ts` completely and averaged every value recorded for the entity across the entire dataset. That introduces both same-timestamp leakage (`ts == cutoff_ts`) and future leakage (`ts > cutoff_ts`). The correct contract is a strictly causal mean over `ts < cutoff_ts`, returning `default` when no prior records exist.
3. **Inner-join entity drop (`joiner.py`)**: `build_feature_table` executed `continue` whenever `entity_recs` was empty or `asof_val` was `None`. That silently converted the promised left join into an inner join, dropping cold-start users and entities whose first feature appeared after the event.

## Mathematical Intuition

For a prediction event at time `t`, the valid information set is the filtration `F(t)` of observations stamped at or before `t` (and strictly `< t` for lagged aggregates when the current row itself may contain target-coupled state). Formally:

- As-of feature: `x_asof(t) = val(argmax_{s <= t} s)`, or `default` if `{s : s <= t}` is empty.
- Prior rolling mean: `x_mean(t) = (1 / |S|) * sum_{s in S} val(s)` where `S = {s : s < t}`, or `default` if `S` is empty.

Letting even a single `s > t` enter `F(t)` breaks causal ordering and makes the empirical loss underestimate true generalization error.

## Production Failure Signature

In production, this exact trio produces a recognizable pattern:

- Offline AUC/F1 rises sharply without any model architecture change.
- Feature distributions show suspicious correlation between aggregates and the label, especially for high-activity entities.
- Serving logs show missing predictions, dropped cohorts, or severe skew for new users whose entity IDs are absent from the feature store.
- Backfills overwrite historical snapshots if no cutoff filter is enforced.

## Complexity

Grouping feature rows by `entity_id` takes `O(F)` time and space for `F` feature rows. Sorting each entity's timeline once enables binary search (`bisect_right`) in `O(log k)` per event where `k` is the number of rows for that entity, or `O(k)` per event with a linear scan. For large offline joins, sorting both tables by `(entity_id, timestamp)` and performing a two-pointer merge runs in `O((E + F) log(E + F))`.

## Prevention

- Use dedicated point-in-time join operators (`merge_asof` with `direction='backward'`, or SQL `ASOF JOIN`) rather than hand-rolled filtering loops.
- Enforce strict monotonic time contracts in unit tests by injecting extreme sentinel values (such as `999.0`) at `ts > event_ts` and verifying they never affect output features.
- Always include cold-start entities and pre-history events in integration tests to verify left-join row-count invariance: `len(output_rows) == len(input_events)`.
- Log null/default fill rates per cohort in serving to detect unexpected drops or join mismatches early.
