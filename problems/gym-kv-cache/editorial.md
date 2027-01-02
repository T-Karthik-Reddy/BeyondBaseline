# Editorial: K-Means Guarantees & Edge Cases

Lloyd's K-Means algorithm partitions `N` points in `D` dimensions into `K` clusters by minimizing the within-cluster sum of squared Euclidean distances (inertia):

```text
J(labels, μ) = Σ_{i=0}^{N-1} ||x_i - μ_{label_i}||²
```

Because jointly optimizing discrete assignments and continuous centroids is NP-hard, K-Means alternates between two exact coordinate-descent steps, each guaranteed to be **monotonically non-increasing** in `J`:

1. **Assignment (E-step):** Fix `μ`, assign each `x_i` to `argmin_j ||x_i - μ_j||²`.
2. **Update (M-step):** Fix `labels`, set each non-empty `μ_j` to the arithmetic mean of its assigned points—the unique global minimizer of squared error for that cluster.

## Solution Walkthrough

- **`assign_clusters(X, centroids)`**: The **reference solution** broadcasts `diff = X[:, None, :] - C[None, :, :]` and sums `diff * diff` along the last axis. The **alternative solution** expands the squared norm as `||x||² + ||c||² - 2·x·cᵀ`, turning the inner loop into a BLAS matrix multiply `X @ C.T`.
- **`update_centroids(X, labels, k, old_centroids)`**: Start with a copy of `old_centroids`. For each cluster `j`, update `new_c[j]` only when the cluster is non-empty (`np.any(mask)` or `counts[j] > 0`).
- **`kmeans(X, init_centroids, max_iters, tol)`**: In each iteration, assign points, append inertia to `inertia_history`, update centroids, compute `shift = max_j ||next_c[j] - centroids[j]||`, replace `centroids`, and break early if `shift < tol`. **After the loop ends**, call `labels = assign_clusters(X, centroids)` one final time so the returned labels always match the returned centroids.

## Complexity

For `T` iterations, `N` points, `K` clusters, and `D` dimensions:
- Broadcast difference: `O(T · N · K · D)` time and `O(N · K · D)` peak memory.
- Expanded dot product: `O(T · N · K · D)` FLOPs (often faster via BLAS) and only `O(N · K)` distance matrix memory.

## Edge Cases & Pitfalls

- **Empty clusters:** Calling `X[mask].mean(axis=0)` on an empty slice emits `NaN`, poisoning every subsequent distance and `argmin`. Always guard and preserve `old_centroids[j]`.
- **Label staleness:** Returning the `labels` computed *before* the last centroid update violates consistency between `centroids` and `labels`.
- **Catastrophic cancellation in `||x||² + ||c||² - 2·x·cᵀ`:** For nearly identical points with large coordinates, this expansion can produce tiny negative numbers like `-1e-15`. `argmin` is unaffected, though taking `sqrt` would produce `NaN`.
- **In-place mutation:** Always copy `init_centroids` and `old_centroids` before modifying.

## Production Lessons

K-Means only converges to a local minimum, so production pipelines run multiple restarts with **K-Means++** seeding (choosing initial centroids with probability proportional to squared distance to the nearest existing centroid) and switch to Mini-Batch K-Means or FAISS for million-scale datasets.
