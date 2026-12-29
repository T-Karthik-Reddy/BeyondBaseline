# Editorial: Eliminating Temporal Leakage in Time-Series Pipelines

1. **Random Splits Destroy Temporal Order**: Shuffling rows places `t+1` in train and `t` in test, turning forecasting into nearest-neighbor interpolation across adjacent hours. Always sort by timestamp and verify `max(train.timestamp) < min(test.timestamp)`.
2. **Centered Rolling Windows (`center=True`)**: Pandas `rolling(window, center=True)` averages `[t - w//2, ..., t + w//2]`. Always keep `center=False` (the causal default) in production feature pipelines.
3. **Negative Shifts & Backfill**: `series.shift(-1)` and `.bfill()` pull future observations backward in time. For leading NaNs at `t=0`, fill with current-step values or drop the warmup prefix rather than backfilling from `t=1`.
4. **Black-Box Causality Testing**: Perturbing future rows (`t >= cut`) and asserting invariance of `features[:cut]` catches every form of future peeking—regardless of how features are computed.
