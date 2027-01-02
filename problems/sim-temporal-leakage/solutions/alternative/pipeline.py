import numpy as np

import features
import splitter


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


class _PolyLogRegPipeline:
    """Alternative valid model using standardized features + quadratic terms with L2 logistic regression."""

    def __init__(self, C: float = 0.5, max_iter: int = 50):
        self.C = float(C)
        self.max_iter = int(max_iter)

    def _expand(self, Xs: np.ndarray) -> np.ndarray:
        return np.hstack([Xs, Xs * Xs])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PolyLogRegPipeline":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        Xf = self._expand((X - self.mean_) / self.scale_)

        n, d = Xf.shape
        Xa = np.column_stack([np.ones(n, dtype=np.float64), Xf])
        theta = np.zeros(d + 1, dtype=np.float64)
        lam = 1.0 / max(self.C, 1e-12)
        reg = np.full(d + 1, lam, dtype=np.float64)
        reg[0] = 1e-8
        reg_mat = np.diag(reg)

        for _ in range(self.max_iter):
            p = _sigmoid(Xa @ theta)
            grad = Xa.T @ (p - y) + reg * theta
            w = np.maximum(p * (1.0 - p), 1e-8)
            H = (Xa * w[:, None]).T @ Xa + reg_mat
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            theta -= step
            if float(np.max(np.abs(step))) < 1e-8:
                break
        self.theta_ = theta
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xf = self._expand((np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_)
        Xa = np.column_stack([np.ones(len(Xf), dtype=np.float64), Xf])
        p1 = _sigmoid(Xa @ self.theta_)
        return np.column_stack([1.0 - p1, p1])


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return (float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def fit_and_evaluate(df, test_frac: float = 0.25, seed: int = 101) -> dict:
    _ = seed
    feat_df = features.build_features(df)
    train_df, test_df = splitter.split_train_test(feat_df, test_frac=test_frac, seed=seed)

    cols = list(features.FEATURE_COLS)
    X_train = train_df[cols].to_numpy(dtype=np.float64)
    y_train = train_df["spike_next_hour"].to_numpy(dtype=np.int64)
    X_test = test_df[cols].to_numpy(dtype=np.float64)
    y_test = test_df["spike_next_hour"].to_numpy(dtype=np.int64)

    clf = _PolyLogRegPipeline(C=0.5, max_iter=50)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": clf,
        "feature_cols": cols,
        "train_df": train_df,
        "test_df": test_df,
        "roc_auc": float(_roc_auc_score(y_test, probs)),
        "accuracy": float(np.mean(preds == y_test)),
    }
