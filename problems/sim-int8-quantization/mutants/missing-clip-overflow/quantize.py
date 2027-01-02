import numpy as np


def quantize_int8(x: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Quantize floating-point values to signed int8 [-128, 127]."""
    arr = np.asarray(x, dtype=np.float64)
    # BUG: missing np.clip(..., -128, 127) causes wrap-around overflow on cast!
    return np.round(arr / scale + zero_point).astype(np.int8)


def quantize_uint8(x: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Quantize floating-point values to unsigned uint8 [0, 255]."""
    arr = np.asarray(x, dtype=np.float64)
    # BUG: missing np.clip(..., 0, 255) causes wrap-around overflow on cast!
    return np.round(arr / scale + zero_point).astype(np.uint8)
