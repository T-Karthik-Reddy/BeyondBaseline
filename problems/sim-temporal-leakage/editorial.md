# Editorial: Eliminating Temporal Leakage in Time-Series Pipelines

Predicting `spike_next_hour` with 0.99 offline ROC-AUC that drops near random guessing in production is the hallmark of temporal leakage. Whenever future observations enter either feature construction or train/test partitioning, offline evaluation measures interpolation rather than forecasting.

## Root Causes & Math

1. **Random splitting across time (`random-split`, `splitter.py`)**: Calling `df.sample(frac=1.0, random_state=seed)` interleaves timestamps between train and test. Because operational demand is strongly autocorrelated, placing `t + 1` in `train_df` and `t` in `test_df` lets the classifier interpolate between neighboring hours using future context unavailable in live serving.
2. **Centered rolling windows (`centered-rolling`, `features.py`)**: Pandas `rolling(window=5, min_periods=1, center=True)` computes `(1 / 5) · Σ x_{t+k}` for `k ∈ {-2, -1, 0, +1, +2}`. Steps `+1` and `+2` directly leak upcoming demand levels into the current hour's feature vector.
3. **Negative lag shift (`future-lag`, `features.py`)**: `out["demand"].shift(-1)` pulls `demand[t + 1]` straight into row `t` as `demand_next_peek`. For a target defined from next-hour demand spikes, a negative shift leaks the label generator itself.

## Solution Walkthrough

- **`splitter.py`**: Sort by `timestamp` ascending, compute `n_test = max(1, int(len(ordered) * test_frac))` and `cut = len(ordered) - n_test`, then slice contiguously: `train_df = ordered.iloc[:cut]` and `test_df = ordered.iloc[cut:]`. This enforces the strict chronological boundary `max(train_df["timestamp"]) < min(test_df["timestamp"])`.
- **`features.py`**: Sort by `timestamp` before computing any sequential operator. Replace negative shifts with strictly causal lags (`shift(1)` and `shift(2)`), fill initial leading NaNs using only present/past values (`.fillna(out["demand"])` and `.fillna(out["demand_lag_1"])` — never `.bfill()`), compute `demand_roll_mean_5` with `center=False`, and compute `demand_diff_1 = demand - demand_lag_1`.
- **`pipeline.py`**: Preserve chronological ordering, call `build_features` and `split_train_test`, and wrap `StandardScaler` + `LogisticRegression` inside a scikit-learn `Pipeline` fit strictly on `train_df`.

## Complexity & Tradeoffs

Sorting takes `O(N log N)` once; causal shifts and rolling means run in `O(N)`. Keeping `min_periods=1` with present-value fill retains the earliest rows (`t = 0, 1`) without dropping data, though it slightly dampens variance in `demand_diff_1` at `t = 0` (`demand_diff_1[0] = 0`). On long histories, dropping the `window - 1` warmup rows is an equally valid leakage-free alternative.

## Edge Cases & Diagnostic Pitfalls

- **Black-box causality testing**: Take a dataframe, copy it, dramatically perturb all rows at `t >= cut` (e.g., multiply `demand` by `1000` or add `+500`), run `build_features` on both copies, and assert `features[:cut]` is **bitwise identical** between original and perturbed runs. This single behavioral invariant catches `centered-rolling`, `future-lag`, `.bfill()`, and any hidden global normalization simultaneously.
- **Hidden `bfill()` traps**: Even with `shift(1)`, calling `.bfill()` to clear the leading NaN at `t = 0` pulls `t = 1` backward and breaks causality.

## Production Lesson

Forecasting pipelines must satisfy causality as an invariant, not a convention. Combine strict chronological splits, `max(train.timestamp) < min(test.timestamp)` assertions, and automated future-perturbation tests in CI before trusting any offline AUC.
