import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    x = np.asarray(z, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def bce_loss(
    logits: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    l2: float = 0.0,
) -> float:
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    # log(1 + exp(z)) computed via logaddexp(0, z)
    loss = float(np.mean(np.logaddexp(0.0, z) - yt * z))
    if w is not None and l2 != 0.0:
        wv = np.asarray(w, dtype=np.float64)
        loss += 0.5 * (l2 / len(z)) * float(np.dot(wv, wv))
    return loss


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 600,
    l2: float = 0.0,
) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        err = sigmoid(X @ w + b) - yt
        w -= lr * ((err @ X) / n + (l2 / n) * w)
        b -= lr * float(err.mean())
    return w, float(b)
