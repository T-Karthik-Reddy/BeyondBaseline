import numpy as np


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    pred = np.dot(np.asarray(X, dtype=np.float64), np.asarray(w, dtype=np.float64)) + float(b)
    diff = pred - np.asarray(y, dtype=np.float64)
    return float(np.dot(diff, diff) / diff.shape[0])


def compute_gradients(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    residuals = (X @ w + b) - y
    dw = 2.0 * np.mean(X * residuals[:, None], axis=0)
    db = float(2.0 * np.mean(residuals))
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
    history = []
    for _ in range(steps):
        loss = mse_loss(X, y, w, b)
        history.append(loss)
        dw, db = compute_gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db
    return w, float(b), history
