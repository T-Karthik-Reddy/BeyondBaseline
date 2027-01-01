import numpy as np


def gaussian_nb_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, var_smoothing: float = 1e-9):
    classes = np.sort(np.unique(y_train))
    joint = np.zeros((len(X_test), len(classes)), dtype=np.float64)
    for idx, c in enumerate(classes):
        Xc = X_train[y_train == c]
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + var_smoothing
        log_prior = np.log(len(Xc) / len(X_train))
        log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X_test - mu) ** 2) / var, axis=1)
        joint[:, idx] = log_prior + log_lik
    m = np.max(joint, axis=1, keepdims=True)
    log_norm = m + np.log(np.sum(np.exp(joint - m), axis=1, keepdims=True))
    log_probs = joint - log_norm
    preds = classes[np.argmax(log_probs, axis=1)]
    return preds.astype(np.int64), log_probs
