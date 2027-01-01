import numpy as np


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1))])
    reg = np.eye(d + 1) * alpha
    reg[d, d] = 0.0
    theta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    return theta[:-1], float(theta[-1])
