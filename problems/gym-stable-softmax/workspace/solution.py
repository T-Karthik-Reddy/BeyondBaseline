import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over the last axis."""
    x = np.asarray(logits, dtype=np.float64)
    # TODO: shift logits for numerical stability before exponentiating
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean cross-entropy loss from raw logits and integer targets."""
    # TODO: use the log-sum-exp formulation to avoid log(0)
    probs = softmax(logits)
    idx = np.arange(len(targets))
    return float(-np.mean(np.log(probs[idx, targets])))


def cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return d(loss)/d(logits) for mean cross-entropy loss."""
    # TODO: implement exact analytical gradient
    x = np.asarray(logits, dtype=np.float64)
    return np.zeros_like(x)
