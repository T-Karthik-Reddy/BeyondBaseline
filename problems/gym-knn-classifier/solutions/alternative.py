import numpy as np


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 3) -> np.ndarray:
    t2 = np.sum(X_test ** 2, axis=1, keepdims=True)
    tr2 = np.sum(X_train ** 2, axis=1, keepdims=True).T
    dists = np.maximum(0.0, t2 + tr2 - 2.0 * (X_test @ X_train.T))
    preds = []
    for row in dists:
        idx = np.argpartition(row, k - 1)[:k]
        vals, counts = np.unique(y_train[idx], return_counts=True)
        preds.append(int(vals[np.argmax(counts)]))
    return np.asarray(preds, dtype=np.int64)
