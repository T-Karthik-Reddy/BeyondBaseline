import numpy as np


def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    x_norm = np.sum(X * X, axis=1, keepdims=True)
    c_norm = np.sum(C * C, axis=1)[None, :]
    dists_sq = x_norm + c_norm - 2.0 * (X @ C.T)
    return np.argmin(dists_sq, axis=1).astype(np.int64)


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    old_centroids: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    out = np.array(old_centroids, dtype=np.float64, copy=True)
    counts = np.bincount(labels, minlength=k)
    for j in range(k):
        if counts[j] > 0:
            out[j] = np.sum(X[labels == j], axis=0) / counts[j]
    return out


def kmeans(
    X: np.ndarray,
    init_centroids: np.ndarray,
    max_iters: int = 50,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    X = np.asarray(X, dtype=np.float64)
    C = np.array(init_centroids, dtype=np.float64, copy=True)
    hist = []
    for _ in range(max_iters):
        lbl = assign_clusters(X, C)
        hist.append(float(np.sum((X - C[lbl]) ** 2)))
        C_new = update_centroids(X, lbl, len(C), C)
        if np.max(np.sqrt(np.sum((C_new - C) ** 2, axis=1))) < tol:
            C = C_new
            break
        C = C_new
    return C, assign_clusters(X, C), hist
