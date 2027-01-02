# Editorial: Vectorized K-Nearest Neighbors

## Intuition & Mathematical Formulation

K-Nearest Neighbors (KNN) is a non-parametric, lazy learner: there is no fitting step, and every prediction searches the training set directly. Given a test point `x`, we rank all training points `xⱼ` by Euclidean distance `‖x − xⱼ‖₂`, select the `k` closest neighbors, and output the majority class among their labels.

A key optimization is omitting the square root. Because `√u` is strictly monotonically increasing for `u ≥ 0`, ranking by squared Euclidean distance `‖x − xⱼ‖₂² = ∑_d (x_d − xⱼ_d)²` produces the exact same neighbor ordering while saving an expensive `sqrt` on every pair.

## Algorithm Walkthrough

The reference implementation computes all pairwise squared distances via NumPy broadcasting:

```python
diffs = X_test[:, None, :] - X_train[None, :, :]
dists = np.sum(diffs * diffs, axis=2)
nn_idx = np.argsort(dists, axis=1)[:, :k]
nn_labels = y_train[nn_idx]
preds = [int(np.argmax(np.bincount(row))) for row in nn_labels]
return np.asarray(preds, dtype=np.int64)
```

Inserting singleton axes turns `(N_test, D)` and `(N_train, D)` into broadcast-compatible `(N_test, 1, D)` and `(1, N_train, D)`, yielding a 3D `diffs` tensor of shape `(N_test, N_train, D)`. Squaring and summing over axis `2` collapses the feature dimension into the `(N_test, N_train)` squared-distance matrix `dists`.

`np.argsort(dists, axis=1)[:, :k]` retrieves the indices of the `k` smallest distances per test point, and indexing `y_train[nn_idx]` maps those indices to class labels. For each row, `np.bincount(row)` counts occurrences of every integer class starting from `0`, and `np.argmax` returns the index of the maximum count—automatically breaking ties in favor of the **smallest class index**.

## Complexity

Let `N_test`, `N_train`, and `D` be the test count, training count, and feature dimension.
- **Time**: `O(N_test × N_train × D)` to compute squared distances, `O(N_test × N_train log N_train)` for `argsort`, and `O(N_test × k)` for majority voting.
- **Space**: `O(N_test × N_train × D)` because `diffs` is materialized explicitly before summing.

## Edge Cases & Pitfalls

- **3D memory explosion**: Broadcasting `diffs` allocates `N_test × N_train × D × 8` bytes in `float64`. Using the expanded identity `‖x‖² + ‖y‖² − 2 x yᵀ` shrinks peak memory to `O(N_test × N_train)` and leverages BLAS GEMM, though it can lose precision to catastrophic cancellation when points are nearly identical.
- **Non-negative integer labels**: `np.bincount` requires non-negative integer class labels; negative or string labels require remapping first.
- **Feature scaling**: Unscaled features with large variance dominate Euclidean distance completely.

## Production Lessons

Exact KNN degrades in high dimensions (the curse of dimensionality) and scales linearly per query. In production, always standardize features before distance computation, batch `X_test` to bound memory, and consider KD-trees/Ball trees for low-dimensional data (`D < 20`) or ANN indices (HNSW) for high-dimensional embeddings.
