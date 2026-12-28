import numpy as np


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Apply LayerNorm across the last dimension with affine transform."""
    # TODO: normalize x over axis=-1 with population variance, then scale/shift
    return np.asarray(x, dtype=np.float64)
