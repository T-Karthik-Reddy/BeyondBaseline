import numpy as np


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    d = arr.shape[-1]
    mean = np.sum(arr, axis=-1, keepdims=True) / d
    centered = arr - mean
    var = np.sum(centered ** 2, axis=-1, keepdims=True) / d
    inv_std = 1.0 / np.sqrt(var + eps)
    return centered * inv_std * np.asarray(gamma, dtype=np.float64) + np.asarray(beta, dtype=np.float64)
