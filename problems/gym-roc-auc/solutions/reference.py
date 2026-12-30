import numpy as np


def _counts(y_true, scores):
    """Positives and negatives at each distinct score, from low to high."""
    y = np.asarray(y_true).astype(np.int64)
    values, group = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    total = np.bincount(group, minlength=len(values))
    pos = np.bincount(group[y == 1], minlength=len(values))
    return pos, total - pos


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = _counts(y_true, scores)
    if pos.sum() == 0 or neg.sum() == 0:
        raise ValueError("ROC AUC needs both classes")
    neg_below = np.cumsum(neg) - neg
    wins = np.sum(pos * (neg_below + 0.5 * neg))
    return float(wins / (float(pos.sum()) * float(neg.sum())))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = _counts(y_true, scores)
    if pos.sum() == 0:
        raise ValueError("average precision needs at least one positive")
    tp = np.cumsum(pos[::-1])
    predicted = np.cumsum((pos + neg)[::-1])
    return float(np.sum(pos[::-1] / pos.sum() * tp / predicted))
