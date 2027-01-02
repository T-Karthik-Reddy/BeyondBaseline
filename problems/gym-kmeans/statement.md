# K-Means Clustering

Implement Lloyd's K-Means algorithm from scratch using **NumPy** only.

### 1. `assign_clusters(X, centroids)`
- Inputs: data matrix `X` of shape `(N, D)` and `centroids` of shape `(K, D)`.
- Output: integer label array of shape `(N,)` assigning each point to its nearest centroid by Euclidean distance.

### 2. `update_centroids(X, labels, k, old_centroids)`
- Computes the mean of all points assigned to each cluster, returning shape `(K, D)`.
- If a cluster receives **zero** points, preserve `old_centroids[j]` instead of producing `NaN`.

### 3. `kmeans(X, init_centroids, max_iters=50, tol=1e-6)`
- Repeats: assign points, compute **inertia** (the sum of squared Euclidean distances from every point to its assigned centroid), and update centroids.
- Stops early when the largest Euclidean movement of any centroid is strictly less than `tol`.
- Returns a 3-tuple: `(centroids, labels, inertia_history)`, where `labels` matches the final returned `centroids`.

## Constraints
- Use `numpy` only (no scikit-learn).
- Inertia must be **monotonically non-increasing** across iterations.
