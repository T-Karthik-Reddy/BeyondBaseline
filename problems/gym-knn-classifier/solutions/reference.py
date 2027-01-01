import numpy as np


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 3) -> np.ndarray:
    diffs = X_test[:, None, :] - X_train[None, :, :]
    dists = np.sum(diffs * diffs, axis=2)
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    nn_labels = y_train[nn_idx]
    preds = [int(np.argmax(np.bincount(row))) for row in nn_labels]
    return np.asarray(preds, dtype=np.int64)
