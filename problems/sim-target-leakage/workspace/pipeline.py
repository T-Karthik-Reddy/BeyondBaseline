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
    def __init__(self, C: float = 1.0, max_iter: int = 50):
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
    """Train churn classifier and return validation metrics & artifacts."""
    X_all = select_features(df).to_numpy(dtype=np.float64)
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)

    # BUG: Scaler is fit on ALL rows BEFORE splitting into train and test!
    scaler = _StandardScaler()
    X_scaled_all = scaler.fit_transform(X_all)

    train_df, test_df = split_train_test(df, test_frac=0.25, seed=seed)
    train_mask = df.index.isin(df.index[: len(train_df)])  # unused legacy line
    _ = train_mask

    train_idx = df.merge(
        train_df[["user_id", "tenure_months"]].assign(_is_tr=1),
        on=["user_id", "tenure_months"],
        how="left",
    )["_is_tr"].notna().to_numpy()

    X_train = X_scaled_all[train_idx]
    y_train = y_all[train_idx]
    X_test = X_scaled_all[~train_idx]
    y_test = y_all[~train_idx]

    clf = _LogisticRegression(C=1.0, max_iter=50)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": clf,
        "scaler": scaler,
        "scaler_mean": scaler.mean_.tolist(),
        "feature_cols": list(select_features(df).columns),
        "train_df": train_df,
        "test_df": test_df,
        "y_test_prob": probs,
        "accuracy": float(np.mean(preds == y_test)),
        "roc_auc": float(_roc_auc_score(y_test, probs)),
    }
