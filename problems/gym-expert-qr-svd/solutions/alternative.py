import numpy as np


def modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Alternative valid Householder QR decomposition with positive R diagonal."""
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("A must be 2D")
    m, n = M.shape
    if n < 1 or m < n:
        raise ValueError("Require m >= n >= 1")

    R_full = M.copy()
    Q_full = np.eye(m, dtype=np.float64)

    for k in range(n):
        x = R_full[k:, k].copy()
        norm_x = float(np.linalg.norm(x))
        if norm_x <= 1e-12:
            raise ValueError("Matrix is rank-deficient")
        sign = 1.0 if x[0] >= 0.0 else -1.0
        u = x.copy()
        u[0] += sign * norm_x
        u_norm = float(np.linalg.norm(u))
        if u_norm <= 1e-15:
            continue
        v = u / u_norm
        R_full[k:, k:] -= 2.0 * np.outer(v, v @ R_full[k:, k:])
        Q_full[:, k:] -= 2.0 * np.outer(Q_full[:, k:] @ v, v)

    Q = Q_full[:, :n].copy()
    R = np.triu(R_full[:n, :n]).copy()
    for i in range(n):
        if abs(R[i, i]) <= 1e-12:
            raise ValueError("Matrix is rank-deficient")
        if R[i, i] < 0.0:
            R[i, :] *= -1.0
            Q[:, i] *= -1.0
    return Q, R


def back_substitution(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != R.shape[1] or y.shape != (R.shape[0],):
        raise ValueError("shape mismatch")
    n = R.shape[0]
    x = np.empty(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        if abs(R[i, i]) <= 1e-12:
            raise ValueError("singular R")
        s = sum(float(R[i, j] * x[j]) for j in range(i + 1, n))
        x[i] = (float(y[i]) - s) / float(R[i, i])
    return x


def qr_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    Q, R = modified_gram_schmidt(A)
    if b.shape != (Q.shape[0],):
        raise ValueError("b shape mismatch")
    return back_substitution(R, Q.T @ b)
