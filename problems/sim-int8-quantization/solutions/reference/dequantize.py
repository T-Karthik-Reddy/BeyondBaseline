import numpy as np


def dequantize(q: np.ndarray, scale: float, zero_point: int = 0) -> np.ndarray:
    """Reconstruct floating-point tensor from quantized integers."""
    q_f = np.asarray(q, dtype=np.float64)
    return (q_f - float(zero_point)) * float(scale)
