import numpy as np

from features import TARGET_COL, select_features
from splitter import split_train_test


class _StandardScaler:
    def fit(self, X: np.ndarray) -> "_StandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


class _LogisticRegression:
    def __init__(self, C: float = 0.8, max_iter: int = 50):
        self.C = float(C)
        self.max_iter = int(max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_LogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        Xa = np.column_stack([np.ones(n, dtype=np.float64), X])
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
        X = np.asarray(X, dtype=np.float64)
        Xa = np.column_stack([np.ones(len(X), dtype=np.float64), X])
        p1 = _sigmoid(Xa @ self.theta_)
        return np.column_stack([1.0 - p1, p1])


class _Pipeline:
    def __init__(self, scaler: _StandardScaler, model: _LogisticRegression):
        self.named_steps = {"standardscaler": scaler, "logisticregression": model}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Pipeline":
        Xs = self.named_steps["standardscaler"].fit_transform(X)
        self.named_steps["logisticregression"].fit(Xs, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.named_steps["standardscaler"].transform(X)
        return self.named_steps["logisticregression"].predict_proba(Xs)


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


def fit_and_evaluate(df, seed: int = 707) -> dict:
    train_df, test_df = split_train_test(df, test_frac=0.25, seed=seed)
    X_tr = select_features(train_df).to_numpy(dtype=np.float64)
    y_tr = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    X_te = select_features(test_df).to_numpy(dtype=np.float64)
    y_te = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    pipe = _Pipeline(_StandardScaler(), _LogisticRegression(C=0.8, max_iter=50))
    pipe.fit(X_tr, y_tr)
    scaler = pipe.named_steps["standardscaler"]
    probs = pipe.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": pipe,
        "scaler": scaler,
        "scaler_mean": scaler.mean_.tolist(),
        "feature_cols": list(select_features(train_df).columns),
        "train_df": train_df,
        "test_df": test_df,
        "y_test_prob": probs,
        "accuracy": float(np.mean(preds == y_te)),
        "roc_auc": float(_roc_auc_score(y_te, probs)),
    }
