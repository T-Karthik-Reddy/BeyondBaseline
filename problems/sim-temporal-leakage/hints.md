## Hint 1 — Conceptual
A feature at timestamp `t` is strictly causal only if perturbing rows with timestamp `> t` leaves the feature matrix at all timestamps `<= t` bit-for-bit identical.

## Hint 2 — Diagnostic
In `test_diagnosis.py`, copy `df`, add `+500.0` to `demand` for `df.iloc[cut:]`, recompute `build_features`, and assert `np.allclose` on rows `[:cut]`. Also assert `train_df["timestamp"].max() < test_df["timestamp"].min()`.

## Hint 3 — Implementation
In `features.py`, replace `shift(-1)` with positive lags (`shift(1)`, `shift(2)`) and remove `center=True` from `rolling(...)`. In `splitter.py`, sort by `"timestamp"` and slice at `int(len(df) * (1.0 - test_frac))`.
