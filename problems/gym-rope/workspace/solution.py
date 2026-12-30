import numpy as np


def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """Rotate feature pairs (2i, 2i+1) of x (..., T, D) by positions * base**(-2i/D)."""
    # TODO
    return np.array(x, dtype=np.float64)
