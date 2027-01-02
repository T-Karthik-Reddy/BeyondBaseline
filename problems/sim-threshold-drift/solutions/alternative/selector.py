"""Alternative valid validation-set threshold selector using max()."""
from __future__ import annotations

import numpy as np

from metrics import precision_recall_f1


def select_best_threshold(
    train_scores: np.ndarray,
    train_labels: np.ndarray,
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    candidates: list[float],
) -> float:
    vs = np.asarray(val_scores, dtype=float)
    vl = np.asarray(val_labels, dtype=int)
    scored = [
        (precision_recall_f1(vl, (vs >= float(t)).astype(int))["f1"], -idx, float(t))
        for idx, t in enumerate(candidates)
    ]
    return max(scored)[2]
