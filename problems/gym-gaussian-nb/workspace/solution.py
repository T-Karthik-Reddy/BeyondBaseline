import numpy as np


def gaussian_nb_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, var_smoothing: float = 1e-9):
    # TODO: Compute log-space Gaussian NB posteriors and predictions
    return np.zeros(len(X_test), dtype=np.int64), np.zeros((len(X_test), len(np.unique(y_train))))
