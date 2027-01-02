import numpy as np


def modified_gram_schmidt(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("A must be a 2D array")
    m, n = M.shape
    if n < 1 or m < n:
        raise ValueError("A must have shape (m, n) with m >= n >= 1")

    V = M.copy()
    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        norm = float(np.linalg.norm(V[:, i]))
        if norm <= 1e-12:
            raise ValueError(f"Matrix is rank-deficient at column {i}")
        R[i, i] = norm
        q_i = V[:, i] / norm
        Q[:, i] = q_i
        if i + 1 < n:
            coeffs = q_i @ V[:, i + 1 :]
            R[i, i + 1 :] = coeffs
            V[:, i + 1 :] -= np.outer(q_i, coeffs)

    return Q, R


def back_substitution(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    R_arr = np.asarray(R, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if R_arr.ndim != 2 or R_arr.shape[0] != R_arr.shape[1]:
        raise ValueError("R must be a square 2D array")
    n = R_arr.shape[0]
    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError("y must be a 1D array of length n")

    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        diag = float(R_arr[i, i])
        if abs(diag) <= 1e-12:
            raise ValueError(f"Zero or near-zero diagonal at index {i}")
        rhs = float(y_arr[i]) - float(np.dot(R_arr[i, i + 1 :], x[i + 1 :]))
        x[i] = rhs / diag
    return x


def qr_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    b_arr = np.asarray(b, dtype=np.float64)
    Q, R = modified_gram_schmidt(A)
    if b_arr.ndim != 1 or b_arr.shape[0] != Q.shape[0]:
        raise ValueError("b must be a 1D array with length matching A.shape[0]")
    return back_substitution(R, Q.T @ b_arr)
