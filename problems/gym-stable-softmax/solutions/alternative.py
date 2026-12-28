import numpy as np


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.amax(x, axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.add.reduce(np.exp(z), axis=-1, keepdims=True))


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    return np.exp(_log_softmax(x))


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    log_p = _log_softmax(x)
    n = x.shape[0]
    return float(-sum(log_p[i, y[i]] for i in range(n)) / n)


def cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    probs = softmax(x)
    one_hot = np.eye(x.shape[1], dtype=np.float64)[y]
    return (probs - one_hot) / float(x.shape[0])
