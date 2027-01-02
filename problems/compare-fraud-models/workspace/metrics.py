"""This file is finished: you do not need to change it."""
import numpy as np


def average_precision(y, scores):
    """Precision averaged over every fraud row found, going from the highest score down."""
    y, scores = np.asarray(y, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    y, scores = y[order], scores[order]
    last = np.append(scores[1:] != scores[:-1], True)  # equal scores count together
    found, seen = np.cumsum(y)[last], np.flatnonzero(last) + 1
    return float(np.sum(np.diff(found, prepend=0.0) * found / seen) / y.sum())
