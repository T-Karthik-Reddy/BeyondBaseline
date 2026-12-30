import numpy as np


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 0) -> np.ndarray:
    """x: (N, C, H, W), w: (F, C, KH, KW), b: (F,) -> (N, F, OH, OW)"""
    # TODO
    raise NotImplementedError("conv2d")


def conv2d_backward(grad_out: np.ndarray, x: np.ndarray, w: np.ndarray, stride: int = 1, pad: int = 0):
    """Return (dx, dw, db) for a loss whose gradient at the output is grad_out."""
    # TODO
    raise NotImplementedError("conv2d_backward")
