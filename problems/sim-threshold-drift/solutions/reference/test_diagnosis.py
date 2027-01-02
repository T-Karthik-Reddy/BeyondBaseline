"""Diagnosis tests proving each of the three threshold drift bugs."""
import math
import numpy as np

from metrics import precision_recall_f1
from prior import adjust_threshold_for_prior
from selector import select_best_threshold


def run_diagnosis():
    # 1. Prior shift must adjust the threshold via Bayes log-odds.
    adj = adjust_threshold_for_prior(base_threshold=0.5, train_prior=0.5, deploy_prior=0.8)
    expected = 1.0 / (1.0 + math.exp(math.log(4.0)))
    assert abs(adj - expected) < 1e-6, f"expected adjusted threshold {expected:.6f}, got {adj:.6f}"

    # 2. Predicting zero positives must return 0.0 instead of raising ZeroDivisionError.
    m = precision_recall_f1(np.array([0, 1, 1]), np.array([0, 0, 0]))
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0, f"unexpected metrics: {m}"

    # 3. Threshold selection must optimize F1 on holdout val, not train.
    train_scores = np.array([0.2, 0.4, 0.6, 0.9])
    train_labels = np.array([0, 1, 1, 1])  # best at 0.3
    val_scores = np.array([0.2, 0.4, 0.6, 0.9])
    val_labels = np.array([0, 0, 0, 1])    # best at 0.8
    best_t = select_best_threshold(train_scores, train_labels, val_scores, val_labels, [0.3, 0.8])
    assert abs(best_t - 0.8) < 1e-9, f"expected val-optimal threshold 0.8, got {best_t}"


if __name__ == "__main__":
    run_diagnosis()
