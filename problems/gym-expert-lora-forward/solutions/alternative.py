import numpy as np


def _check_dims(A, B, W=None):
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    r, d_in = A.shape
    d_out, r2 = B.shape
    if r <= 0 or r != r2:
        raise ValueError("Rank mismatch")
    if W is not None and W.shape != (d_out, d_in):
        raise ValueError("W shape mismatch")
    return d_out, d_in, r


def lora_forward(x, W, A, B, alpha):
    x = np.asarray(x, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    d_out, d_in, r = _check_dims(A, B, W)
    if x.ndim < 2 or x.shape[-1] != d_in:
        raise ValueError("x shape mismatch")
    scale = float(alpha) / r
    base = np.einsum("...i,oi->...o", x, W)
    mid = np.einsum("...i,ri->...r", x, A)
    delta = np.einsum("...r,or->...o", mid, B)
    return base + scale * delta


def lora_backward(grad_y, x, A, B, alpha):
    grad_y = np.asarray(grad_y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    d_out, d_in, r = _check_dims(A, B)
    if x.ndim < 2 or x.shape[-1] != d_in or grad_y.shape != (*x.shape[:-1], d_out):
        raise ValueError("shape mismatch")
    scale = float(alpha) / r
    # Flatten leading dims via reshape inside einsum by collapsing first axes
    x2 = x.reshape(-1, d_in)
    g2 = grad_y.reshape(-1, d_out)
    grad_B = scale * np.einsum("no,nr,ni->or", g2, np.einsum("ni,ri->nr", x2, A), np.ones((x2.shape[0], 1))) if False else scale * np.einsum("no,nr->or", g2, np.einsum("ni,ri->nr", x2, A))
    grad_A = scale * np.einsum("no,or,ni->ri", g2, B, x2)
    return grad_A, grad_B


def lora_merge(W, A, B, alpha):
    W = np.asarray(W, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    _check_dims(A, B, W)
    scale = float(alpha) / A.shape[0]
    return W.copy() + scale * np.einsum("or,ri->oi", B, A)
