import numpy as np


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 3) -> np.ndarray:
    # TODO: Return majority-vote KNN predictions of shape (len(X_test),)
    return np.zeros(len(X_test), dtype=np.int64)
