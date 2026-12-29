# Editorial: K-Means Guarantees & Edge Cases

K-Means minimizes the within-cluster sum of squares (inertia):
```text
J(C, μ) = Σ_i ||x_i - μ_{c_i}||²
```
Two subtle failure modes appear in production implementations:
- **Empty clusters:** Calling `X[mask].mean(axis=0)` on an empty boolean slice returns `NaN`, poisoning every subsequent distance calculation. Guard with `np.any(mask)` and preserve the previous centroid.
- **Label staleness:** After updating centroids on the final iteration, recompute `labels = assign_clusters(X, centroids)` so the returned labels are consistent with the returned centroids.
