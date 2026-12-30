import numpy as np


def fit_stump(X: np.ndarray, r: np.ndarray):
    n = len(r)
    mean = float(np.mean(r))
    best_gain, best = -np.inf, (0, float("inf"), mean, mean)
    n_left = np.arange(1, n)
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind="stable")
        x, target = X[order, f], r[order]
        sums = np.cumsum(target)
        left, right = sums[:-1], sums[-1] - sums[:-1]
        gain = np.where(x[:-1] < x[1:], left ** 2 / n_left + right ** 2 / (n - n_left), -np.inf)
        i = int(np.argmax(gain)) if n > 1 else 0
        if n > 1 and gain[i] > best_gain:
            best_gain = gain[i]
            best = (f, float((x[i] + x[i + 1]) / 2), float(left[i] / (i + 1)), float(right[i] / (n - i - 1)))
    return best


def _apply(stump, X):
    feature, threshold, left, right = stump
    return np.where(X[:, feature] <= threshold, left, right)


def fit_boosting(X: np.ndarray, y: np.ndarray, n_rounds: int, lr: float):
    start = float(np.mean(y))
    current = np.full(len(y), start)
    stumps = []
    for _ in range(n_rounds):
        stump = fit_stump(X, y - current)
        current = current + lr * _apply(stump, X)
        stumps.append(stump)
    return start, lr, stumps


def predict(model, X: np.ndarray) -> np.ndarray:
    start, lr, stumps = model
    out = np.full(len(X), start)
    for stump in stumps:
        out = out + lr * _apply(stump, X)
    return out
