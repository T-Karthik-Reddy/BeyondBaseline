# K-Means Clustering

Implement Lloyd's K-Means algorithm from scratch using **NumPy** only:

1. `assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray`
   - Given `X` of shape `(N, D)` and `centroids` of shape `(K, D)`, return integer labels of shape `(N,)` assigning each point to its nearest centroid by Euclidean distance.
2. `update_centroids(X: np.ndarray, labels: np.ndarray, k: int, old_centroids: np.ndarray) -> np.ndarray`
   - Returns updated centroids of shape `(K, D)`.
   - If a cluster receives **zero** points, preserve its previous position `old_centroids[j]` rather than producing `NaN`.
3. `kmeans(X: np.ndarray, init_centroids: np.ndarray, max_iters: int = 50, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, list[float]]`
   - Iteratively assigns points, computes inertia, updates centroids, and stops early when the largest centroid shift is below `tol`:
     ```text
     inertia = sum(||x_i - c_{label_i}||^2)
     stop if max(||new_centroids - old_centroids||) < tol
     ```
   - Returns `(centroids, labels, inertia_history)` where `labels` matches the final returned `centroids`.

## Constraints
- Use `numpy` only (no scikit-learn).
- Inertia must be **monotonically non-increasing** across iterations.
