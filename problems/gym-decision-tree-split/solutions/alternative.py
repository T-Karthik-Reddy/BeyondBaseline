import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 0.0
    counts = np.bincount(y)
    p = counts[counts > 0] / float(n)
    return float(1.0 - np.dot(p, p))


def find_best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, d = X.shape
    base = gini_impurity(y)
    best = (-1, 0.0, 0.0)
    for j in range(d):
        order = np.argsort(X[:, j])
        vals = X[order, j]
        ys = y[order]
        for i in range(n - 1):
            if vals[i] == vals[i + 1]:
                continue
            thr = 0.5 * (vals[i] + vals[i + 1])
            left_g = gini_impurity(ys[: i + 1])
            right_g = gini_impurity(ys[i + 1 :])
            gain = base - ((i + 1) * left_g + (n - i - 1) * right_g) / n
            if gain > best[2] + 1e-12:
                best = (j, float(thr), float(gain))
    return best
