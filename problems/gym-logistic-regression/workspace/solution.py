import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    # TODO: handle large positive and negative logits without overflow
    x = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def bce_loss(
    logits: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None = None,
    l2: float = 0.0,
) -> float:
    # TODO: compute stable logit-space binary cross-entropy + L2 term
    p = sigmoid(logits)
    yt = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 600,
    l2: float = 0.0,
) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    return np.zeros(X.shape[1], dtype=np.float64), 0.0
