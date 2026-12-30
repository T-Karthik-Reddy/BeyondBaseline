import numpy as np


def fit_stump(X: np.ndarray, r: np.ndarray):
    """Return (feature, threshold, left_value, right_value) with the lowest squared error."""
    # TODO
    mean = float(np.mean(r))
    return 0, float("inf"), mean, mean


def fit_boosting(X: np.ndarray, y: np.ndarray, n_rounds: int, lr: float):
    """Start from the mean of y, then add lr * stump(residuals) in each round."""
    # TODO
    return float(np.mean(y))


def predict(model, X: np.ndarray) -> np.ndarray:
    # TODO
    return np.full(len(X), model)
