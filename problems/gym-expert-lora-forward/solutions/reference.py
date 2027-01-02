import numpy as np


def _validate_ab(A: np.ndarray, B: np.ndarray) -> tuple[int, int, int]:
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D arrays")
    r, d_in = A.shape
    d_out, r_b = B.shape
    if r < 1 or r != r_b:
        raise ValueError("Invalid rank or mismatched A/B inner dimensions")
    return d_out, d_in, r


def lora_forward(
    x: np.ndarray,
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    d_out, d_in, r = _validate_ab(A, B)
    if W.ndim != 2 or W.shape != (d_out, d_in):
        raise ValueError("W must have shape (d_out, d_in)")
    if x.ndim < 2 or x.shape[-1] != d_in:
        raise ValueError("x must be at least 2D with last dimension d_in")

    scale = float(alpha) / r
    base = x @ W.T
    delta = (x @ A.T) @ B.T
    return base + scale * delta


def lora_backward(
    grad_y: np.ndarray,
    x: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    grad_y = np.asarray(grad_y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    d_out, d_in, r = _validate_ab(A, B)
    if x.ndim < 2 or x.shape[-1] != d_in:
        raise ValueError("x must be at least 2D with last dimension d_in")
    expected_gy_shape = (*x.shape[:-1], d_out)
    if grad_y.shape != expected_gy_shape:
        raise ValueError("grad_y shape must match (*x.shape[:-1], d_out)")

    scale = float(alpha) / r
    x2 = x.reshape(-1, d_in)
    g2 = grad_y.reshape(-1, d_out)

    h = x2 @ A.T  # (N, r)
    grad_B = scale * (g2.T @ h)  # (d_out, r)
    grad_h = scale * (g2 @ B)  # (N, r)
    grad_A = grad_h.T @ x2  # (r, d_in)
    return grad_A, grad_B


def lora_merge(
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    alpha: float,
) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    d_out, d_in, r = _validate_ab(A, B)
    if W.ndim != 2 or W.shape != (d_out, d_in):
        raise ValueError("W must have shape (d_out, d_in)")

    scale = float(alpha) / r
    return W + scale * (B @ A)
