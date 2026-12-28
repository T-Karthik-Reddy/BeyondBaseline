import numpy as np


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    err = X @ w + float(b) - y
    return float(np.mean(err * err))


def compute_gradients(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = X.shape[0]
    err = X @ w + float(b) - y
    dw = (2.0 / n) * (X.T @ err)
    db = float((2.0 / n) * np.sum(err))
    return dw, db


def fit_linear_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.05,
    steps: int = 800,
) -> tuple[np.ndarray, float, list[float]]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    history: list[float] = []
    for _ in range(steps):
        history.append(mse_loss(X, y, w, b))
        dw, db = compute_gradients(X, y, w, b)
        w = w - lr * dw
        b = b - lr * db
    return w, float(b), history
