# Editorial: Hunting Silent Leakage in Tabular ML Pipelines

An offline churn pipeline showing ~99% accuracy while collapsing to 0.58 F1 in shadow deployment almost always suffers from information that cannot exist—or cannot be shared—at inference time. This problem isolates all three canonical leakage mechanisms.

## Root Causes & Math

1. **Post-outcome target proxy (`target-proxy`, `features.py`)**: Including `resolution_refund_flag` puts a column created *after* the churn outcome directly into `X`. Because the proxy correlates nearly deterministically with `churned`, a linear model assigns almost all weight to it and ignores true behavioral predictors (`tenure_months`, `monthly_spend`, `support_tickets_30d`, `usage_drop_ratio`). In production, that column is absent at scoring time, causing immediate collapse.
2. **Entity overlap across splits (`duplicate-users`, `splitter.py`)**: Multi-event customer tables contain multiple rows per `user_id`. Naive row permutation (`rng.permutation(len(df))`) splits snapshots of the same user across train and test. The model exploits entity-specific feature fingerprints, turning generalization into memorization of known users.
3. **Preprocessing leakage (`scaler-before-split`, `pipeline.py`)**: Fitting `StandardScaler` on the full dataset `df` leaks test-set mean `μ_test` and variance `σ_test²` into `X_train`: `μ_full = (N_train / N) · μ_train + (N_test / N) · μ_test`. Even when individual rows are unseen, their distribution shapes training coordinates and inflates offline validation scores.

## Solution Walkthrough

- **`features.py`**: Restrict `FEATURE_COLS` strictly to pre-outcome features observable before the prediction timestamp (`tenure_months`, `monthly_spend`, `support_tickets_30d`, `usage_drop_ratio`), excluding `resolution_refund_flag`.
- **`splitter.py`**: Sort unique `user_id` values (`np.sort(df["user_id"].unique())`), permute at the **entity** level with `seed`, select `n_test = max(1, round(len(unique_users) * test_frac))` test users, and partition rows by `df["user_id"].isin(test_users)`. This guarantees zero user overlap between train and test.
- **`pipeline.py`**: Split first, then call `scaler.fit_transform(X_train_raw)` on `train_df` only and `scaler.transform(X_test_raw)` on `test_df`. Never touch the combined dataframe during fitting.

## Complexity & Tradeoffs

Group splitting runs in `O(N + U log U)` where `U` is unique users, matching row shuffling while respecting entity boundaries. Because row counts per user vary, the test row fraction can drift slightly from `test_frac`; if strict row ratios matter, use stratified group k-fold.

## Edge Cases & Diagnostic Pitfalls

- **Black-box scaler test**: Compare `scaler.mean_` directly to `select_features(train_df).mean()`, or perturb one test row and assert `scaler_mean` and `X_train` predictions are unchanged. This catches `scaler-before-split` regardless of wrapper structure.
- **Entity disjointness**: Always assert `set(train_df["user_id"]).isdisjoint(set(test_df["user_id"]))`.

## Production Lesson

Treat feature availability audits, entity-grouped splitting, and train-only preprocessing as non-negotiable pipeline gates. A realistic ~0.78+ ROC-AUC without leakage beats a fabricated 99% score driven by future or shared-entity signals.
