import numpy as np


def apply_rope(x, positions, base=10000.0):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] % 2:
        raise ValueError("odd feature count")
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    half = pairs.shape[-2]
    turn = np.exp(1j * np.outer(positions, np.exp(-np.log(base) * np.arange(half) / half)))
    rotated = (pairs[..., 0] + 1j * pairs[..., 1]) * turn
    return np.stack([rotated.real, rotated.imag], axis=-1).reshape(x.shape)
