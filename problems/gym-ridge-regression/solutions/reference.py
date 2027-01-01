import numpy as np


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean
    d = X.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
    b = float(y_mean - x_mean @ w)
    return w, b
