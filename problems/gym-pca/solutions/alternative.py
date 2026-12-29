import numpy as np


def fit_pca(X: np.ndarray, n_components: int) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(1, X.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    total = float(np.sum(eigvals))
    return {
        "mean": mean,
        "components": eigvecs[:, :n_components].T,
        "explained_variance_ratio": eigvals[:n_components] / max(total, 1e-12),
    }


def transform(X: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return np.dot(np.asarray(X, dtype=np.float64) - mean, np.asarray(components, dtype=np.float64).T)


def reconstruct(Z: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return np.dot(np.asarray(Z, dtype=np.float64), np.asarray(components, dtype=np.float64)) + mean
