import numpy as np


def fit_pca(X: np.ndarray, n_components: int) -> dict:
    X = np.asarray(X, dtype=np.float64)
    mean = np.mean(X, axis=0)
    Xc = X - mean
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    total_var = float(np.sum(s * s))
    var_ratio = (s[:n_components] ** 2) / max(total_var, 1e-12)
    return {
        "mean": mean,
        "components": vt[:n_components],
        "explained_variance_ratio": var_ratio,
    }


def transform(X: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return (np.asarray(X, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) @ np.asarray(components, dtype=np.float64).T


def reconstruct(Z: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return np.asarray(Z, dtype=np.float64) @ np.asarray(components, dtype=np.float64) + np.asarray(mean, dtype=np.float64)
