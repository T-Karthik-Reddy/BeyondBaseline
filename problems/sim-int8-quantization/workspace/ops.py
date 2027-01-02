import numpy as np

from calibration import compute_qparams
from dequantize import dequantize
from quantize import quantize_int8, quantize_uint8


def roundtrip(x: np.ndarray, symmetric: bool = False) -> tuple[np.ndarray, float, int]:
    """Calibrate, quantize, and dequantize a tensor."""
    scale, zp = compute_qparams(x, symmetric=symmetric)
    if symmetric:
        q = quantize_int8(x, scale, zp)
    else:
        q = quantize_uint8(x, scale, zp)
    return dequantize(q, scale, zp), scale, zp
