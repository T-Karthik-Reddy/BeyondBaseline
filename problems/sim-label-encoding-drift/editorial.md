# Editorial: Drifted Labels

Feature-encoding bugs are some of the most expensive silent failures in production tabular ML because every matrix keeps the exact right shape, dtype, and range while carrying corrupted semantics. All three defects pass unit tests when train and test share the same small vocabulary.

## Root Causes and Math/Intuition

1. **Refitting the encoder on test (`pipeline.py`).** `CategoryEncoder.fit` sorts unique values and assigns `0, 1, 2, ...`. Calling `fit_transform` separately on `test_cats` builds a different bijection whenever even one category is absent or newly introduced. If `"alpha"` is missing from a test batch, `"beta"` silently shifts from ID `1` to ID `0` and `"gamma"` shifts from `2` to `1`. The downstream model interprets every `"beta"` as `"alpha"`, destroying calibration without raising an exception. Fit strictly once on the training split and apply `.transform()` to validation, test, and serving inputs.

2. **Unknown categories colliding with valid class `0` (`encoder.py`).** Using `self.mapping_.get(v, 0)` merges every unseen string (new regions, typos, newly launched SKUs) into whichever category happened to sort first alphabetically. Reserving a dedicated sentinel (`self.unknown_id = -1`) makes out-of-vocabulary rates directly observable in monitoring and prevents silent feature corruption.

3. **Target encoding leakage (`target_encoder.py`).** Computing category means over the entire dataset lets row `i`'s own label `y_i` leak into its encoded feature `x_i`. With rare categories of count `c = 1`, the encoded feature literally *equals* the target label (`x_i = y_i`), inflating cross-validation AUC/RMSE artificially. For every fold `f`, both the category statistics and the global smoothing prior `global_mean` must be computed strictly over rows where `fold != f`. When a category has `c_tr = 0` occurrences outside fold `f`, it must fall back cleanly to the out-of-fold global mean.

## Production Failure Signature

In production, teams notice an unexplained CV-to-online performance cliff, sudden feature distribution shifts on small scoring batches, and unusually high feature importance assigned to class `0` or high-cardinality ID columns.

## Complexity

Let `N` be the number of rows, `C` the number of unique categories, and `K` the number of folds. `CategoryEncoder.fit` runs in `O(N + C log C)` time and `O(C)` space; `.transform` runs in `O(N)`. Computing out-of-fold target means runs in `O(K * N)` with a per-fold scan, or `O(N)` total by subtracting each fold's sums and counts from precomputed global totals.

## Prevention

Use a **label-perturbation invariance test** for all out-of-fold transformers: mutate `y_i` in validation fold `f` by `+100` and assert that every encoded feature in fold `f` remains strictly unchanged. Always test encoders on mismatched train/test vocabularies containing both missing and unseen categories.
