import numpy as np


def compute_qparams(tensor: np.ndarray, symmetric: bool = False) -> tuple[float, int]:
    """Compute (scale, zero_point) for symmetric int8 or asymmetric uint8 quantization."""
    arr = np.asarray(tensor, dtype=np.float64)
    if symmetric:
        max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
        scale = max(max_abs / 127.0, 1e-8)
        return float(scale), 0

    min_val = float(np.min(arr)) if arr.size else 0.0
    max_val = float(np.max(arr)) if arr.size else 0.0
    # Include 0.0 in the dynamic range for standard asymmetric activation quantization.
    min_val = min(min_val, 0.0)
    max_val = max(max_val, 0.0)
    # BUG: divides unsigned uint8 range by 127.0 instead of 255.0.
    scale = max((max_val - min_val) / 127.0, 1e-8)
    zero_point = int(np.clip(np.round(-min_val / scale), 0, 255))
    return float(scale), zero_point
