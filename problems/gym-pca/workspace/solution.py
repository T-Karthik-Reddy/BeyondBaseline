import numpy as np


def fit_pca(X: np.ndarray, n_components: int) -> dict:
    X = np.asarray(X, dtype=np.float64)
    # TODO: center X, compute top n_components principal axes and explained variance ratio
    d = X.shape[1]
    return {
        "mean": np.zeros(d, dtype=np.float64),
        "components": np.zeros((n_components, d), dtype=np.float64),
        "explained_variance_ratio": np.zeros(n_components, dtype=np.float64),
    }


def transform(X: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    # TODO: project centered X onto components
    return np.asarray(X, dtype=np.float64)[:, : components.shape[0]]


def reconstruct(Z: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray:
    # TODO: map projected coordinates Z back to original feature space
    return np.zeros((Z.shape[0], components.shape[1]), dtype=np.float64)
