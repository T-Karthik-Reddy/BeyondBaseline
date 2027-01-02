"""Threshold selection helper."""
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
    """Select the candidate threshold that maximizes F1 on the holdout validation set."""
    # BUG: evaluates candidate thresholds on the training set instead of val_scores/val_labels.
    best_t = float(candidates[0])
    best_f1 = -1.0
    scores = np.asarray(train_scores, dtype=float)
    labels = np.asarray(train_labels, dtype=int)
    for t in candidates:
        preds = (scores >= float(t)).astype(int)
        f1 = precision_recall_f1(labels, preds)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t
