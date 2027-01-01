import numpy as np


def gaussian_nb_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, var_smoothing: float = 1e-9):
    classes = np.unique(y_train)
    rows = []
    for c in classes:
        Xc = X_train[y_train == c]
        mean = np.mean(Xc, axis=0)
        var = np.var(Xc, axis=0) + var_smoothing
        lp = np.log(Xc.shape[0] / X_train.shape[0])
        ll = -0.5 * np.sum(np.log(2.0 * np.pi * var), axis=0) - 0.5 * np.sum(((X_test - mean) ** 2) / var, axis=1)
        rows.append(lp + ll)
    j = np.stack(rows, axis=1)
    mx = j.max(axis=1, keepdims=True)
    log_z = mx + np.log(np.exp(j - mx).sum(axis=1, keepdims=True))
    lprobs = j - log_z
    return classes[np.argmax(lprobs, axis=1)].astype(np.int64), lprobs
