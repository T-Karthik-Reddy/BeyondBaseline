import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    # TODO: return 1 - sum(p_c^2), or 0.0 if empty
    return 0.5


def find_best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    # TODO: return (best_feature, best_threshold, best_gain)
    return -1, 0.0, 0.0
