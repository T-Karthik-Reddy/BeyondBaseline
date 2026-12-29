## Hint 1 — Conceptual
Each step of Lloyd's algorithm either decreases or preserves inertia: assignment minimizes distance for fixed centroids, and averaging minimizes squared error for fixed assignments.

## Hint 2 — Diagnostic
Compute all pairwise squared distances cleanly with broadcasting: `np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)`.

## Hint 3 — Implementation
When updating cluster `j`, check `mask = (labels == j)`. Only replace `new_c[j] = X[mask].mean(axis=0)` when `np.any(mask)` is True; otherwise keep `old_centroids[j]`.
