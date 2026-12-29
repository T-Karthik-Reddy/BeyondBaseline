import numpy as np


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    diff = X[:, None, :] - C[None, :, :]
    dists_sq = np.sum(diff * diff, axis=-1)
    return np.argmin(dists_sq, axis=1).astype(np.int64)


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    old_centroids: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    new_c = np.asarray(old_centroids, dtype=np.float64).copy()
    for j in range(k):
        mask = labels == j
        if np.any(mask):
            new_c[j] = np.mean(X[mask], axis=0)
    return new_c


def kmeans(
    X: np.ndarray,
    init_centroids: np.ndarray,
    max_iters: int = 50,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    X = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(init_centroids, dtype=np.float64).copy()
    k = centroids.shape[0]
    inertia_history: list[float] = []
    for _ in range(max_iters):
        labels = assign_clusters(X, centroids)
        inertia = float(np.sum((X - centroids[labels]) ** 2))
        inertia_history.append(inertia)
        next_centroids = update_centroids(X, labels, k, centroids)
        shift = float(np.max(np.linalg.norm(next_centroids - centroids, axis=1)))
        centroids = next_centroids
        if shift < tol:
            break
    labels = assign_clusters(X, centroids)
    return centroids, labels, inertia_history
