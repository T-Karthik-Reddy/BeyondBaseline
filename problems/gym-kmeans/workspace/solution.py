import numpy as np


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    # TODO: assign each row in X to the nearest centroid index
    X = np.asarray(X, dtype=np.float64)
    return np.zeros(X.shape[0], dtype=np.int64)


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    old_centroids: np.ndarray,
) -> np.ndarray:
    # TODO: compute mean per cluster, preserving old centroid if empty
    return np.asarray(old_centroids, dtype=np.float64).copy()


def kmeans(
    X: np.ndarray,
    init_centroids: np.ndarray,
    max_iters: int = 50,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    centroids = np.asarray(init_centroids, dtype=np.float64).copy()
    labels = assign_clusters(X, centroids)
    return centroids, labels, []
