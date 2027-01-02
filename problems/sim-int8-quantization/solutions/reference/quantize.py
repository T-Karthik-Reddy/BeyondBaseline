import numpy as np


def quantize_int8(x: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Quantize floating-point values to signed int8 [-128, 127] with saturation clipping."""
    arr = np.asarray(x, dtype=np.float64)
    q = np.round(arr / scale + zero_point)
    return np.clip(q, -128, 127).astype(np.int8)


def quantize_uint8(x: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Quantize floating-point values to unsigned uint8 [0, 255] with saturation clipping."""
    arr = np.asarray(x, dtype=np.float64)
    q = np.round(arr / scale + zero_point)
    return np.clip(q, 0, 255).astype(np.uint8)
