import numpy as np


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    edges = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_p = np.maximum(np.histogram(expected, bins=edges)[0] / float(len(expected)), eps)
    a_p = np.maximum(np.histogram(actual, bins=edges)[0] / float(len(actual)), eps)
    return float(np.sum((a_p - e_p) * (np.log(a_p) - np.log(e_p))))
