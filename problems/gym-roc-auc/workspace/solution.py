import numpy as np


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Probability that a random positive outranks a random negative (a tie counts as half)."""
    # TODO: implement without comparing every pair
    return 0.5


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Sum of (recall step) * precision over the distinct scores, from high to low."""
    # TODO
    return 0.0
