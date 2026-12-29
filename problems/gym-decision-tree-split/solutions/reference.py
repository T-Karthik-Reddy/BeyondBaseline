import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / arr.size
    return float(1.0 - np.sum(probs * probs))


def find_best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n, d = X.shape
    parent = gini_impurity(y)
    best_feat = -1
    best_thr = 0.0
    best_gain = 0.0

    for j in range(d):
        uniq = np.unique(X[:, j])
        if uniq.size < 2:
            continue
        thresholds = 0.5 * (uniq[:-1] + uniq[1:])
        col = X[:, j]
        for thr in thresholds:
            left = col <= thr
            n_left = int(np.sum(left))
            n_right = n - n_left
            if n_left == 0 or n_right == 0:
                continue
            g_left = gini_impurity(y[left])
            g_right = gini_impurity(y[~left])
            weighted = (n_left / n) * g_left + (n_right / n) * g_right
            gain = parent - weighted
            if gain > best_gain + 1e-12:
                best_gain = float(gain)
                best_feat = j
                best_thr = float(thr)

    return best_feat, best_thr, best_gain
