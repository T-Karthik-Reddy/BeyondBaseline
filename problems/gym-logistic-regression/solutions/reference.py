import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    x = np.asarray(z, dtype=np.float64)
    pos = x >= 0
    neg = ~pos
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[neg])
    out[neg] = ez / (1.0 + ez)
    return out


def bce_loss(
    logits: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    l2: float = 0.0,
) -> float:
    z = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    per_sample = np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))
    loss = float(np.mean(per_sample))
    if w is not None and l2 > 0.0:
        wa = np.asarray(w, dtype=np.float64)
        loss += float((l2 / (2.0 * z.shape[0])) * np.sum(wa * wa))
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
        p = sigmoid(X @ w + b)
        diff = p - yt
        dw = (X.T @ diff) / n + (l2 / n) * w
        db = float(np.mean(diff))
        w = w - lr * dw
        b = b - lr * db
    return w, float(b)
