import numpy as np


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    edges = np.quantile(expected, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_cnt / len(expected), eps, 1.0)
    a_pct = np.clip(a_cnt / len(actual), eps, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))
