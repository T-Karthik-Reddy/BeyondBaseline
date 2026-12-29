import numpy as np


def forward(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, dict]:
    X = np.asarray(X, dtype=np.float64)
    W1 = np.asarray(W1, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)
    z1 = X @ W1 + b1
    h1 = np.tanh(z1)
    y_hat = h1 @ W2 + b2
    cache = {"X": X, "W1": W1, "b1": b1, "W2": W2, "b2": b2, "z1": z1, "h1": h1}
    return y_hat, cache


def mse_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    diff = np.asarray(y_hat, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.mean(diff * diff))


def backward(y: np.ndarray, y_hat: np.ndarray, cache: dict) -> dict:
    y = np.asarray(y, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    X = cache["X"]
    h1 = cache["h1"]
    W2 = cache["W2"]

    dy_hat = (2.0 / y.size) * (y_hat - y)
    dW2 = h1.T @ dy_hat
    db2 = np.sum(dy_hat, axis=0)
    dh1 = dy_hat @ W2.T
    dz1 = dh1 * (1.0 - h1 * h1)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0)
    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
