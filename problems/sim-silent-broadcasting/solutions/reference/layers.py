import numpy as np


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    mean = np.mean(x_arr, axis=-1, keepdims=True)
    var = np.var(x_arr, axis=-1, keepdims=True)
    x_norm = (x_arr - mean) / np.sqrt(var + eps)
    return gamma * x_norm + beta
