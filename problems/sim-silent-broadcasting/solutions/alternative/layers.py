import numpy as np


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    mean = np.mean(x_arr, axis=-1, keepdims=True)
    centered = x_arr - mean
    inv_std = 1.0 / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps)
    return centered * inv_std * gamma + beta
