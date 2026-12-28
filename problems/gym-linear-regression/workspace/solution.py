import numpy as np


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    # TODO: compute mean squared error
    return 0.0


def compute_gradients(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    # TODO: return analytical (dw, db)
    X = np.asarray(X, dtype=np.float64)
    return np.zeros(X.shape[1], dtype=np.float64), 0.0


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
    # TODO: run batch gradient descent loop and record loss per step
    return w, b, history
