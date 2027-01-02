import numpy as np

import data_gen
import splitter
import threshold


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _precision_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    return tp / float(tp + fp) if (tp + fp) > 0 else 0.0


def _recall_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp / float(tp + fn) if (tp + fn) > 0 else 0.0


class _BalancedLogRegPipeline:
    def __init__(self, C: float = 1.0, max_iter: int = 50):
        self.C = float(C)
        self.max_iter = int(max_iter)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_BalancedLogRegPipeline":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        Xs = (X - self.mean_) / self.scale_

        n, d = Xs.shape
        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(n - n_pos))
        sw = np.where(y == 1.0, n / (2.0 * n_pos), n / (2.0 * n_neg))

        Xa = np.column_stack([np.ones(n, dtype=np.float64), Xs])
        theta = np.zeros(d + 1, dtype=np.float64)
        lam = 1.0 / max(self.C, 1e-12)
        reg = np.full(d + 1, lam, dtype=np.float64)
        reg[0] = 1e-8
        reg_mat = np.diag(reg)

        for _ in range(self.max_iter):
            p = _sigmoid(Xa @ theta)
            grad = Xa.T @ (sw * (p - y)) + reg * theta
            w = np.maximum(sw * p * (1.0 - p), 1e-8)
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
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        Xa = np.column_stack([np.ones(len(Xs), dtype=np.float64), Xs])
        p1 = _sigmoid(Xa @ self.theta_)
        return np.column_stack([1.0 - p1, p1])


def train_and_tune(train_df, val_df, seed: int = 303, max_alert_rate: float = 0.08) -> dict:
    _ = seed
    cols = list(data_gen.FEATURE_COLS)
    X_train = train_df[cols].to_numpy(dtype=np.float64)
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int64)
    X_val = val_df[cols].to_numpy(dtype=np.float64)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int64)

    clf = _BalancedLogRegPipeline(C=1.0, max_iter=50)
    clf.fit(X_train, y_train)

    # BUG (train-threshold-fit): tunes threshold on training probabilities instead of validation!
    train_probs = clf.predict_proba(X_train)[:, 1]
    val_probs = clf.predict_proba(X_val)[:, 1]
    chosen_t = threshold.select_threshold(y_train, train_probs, max_alert_rate=max_alert_rate)
    return {
        "model": clf,
        "threshold": float(chosen_t),
        "val_probs": val_probs,
    }


def fit_and_evaluate(df, seed: int = 303, max_alert_rate: float = 0.08) -> dict:
    train_df, val_df, test_df = splitter.split_data(df, seed=seed)
    res = train_and_tune(train_df, val_df, seed=seed, max_alert_rate=max_alert_rate)
    clf = res["model"]
    t = res["threshold"]

    cols = list(data_gen.FEATURE_COLS)
    X_test = test_df[cols].to_numpy(dtype=np.float64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)
    test_probs = clf.predict_proba(X_test)[:, 1]
    preds = (test_probs >= t).astype(np.int64)

    return {
        "model": clf,
        "threshold": t,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "accuracy": float(np.mean(preds == y_test)),
        "precision": _precision_score(y_test, preds),
        "recall": _recall_score(y_test, preds),
        "alert_rate": float(np.mean(preds)),
    }


if __name__ == "__main__":
    df = data_gen.build_fraud_dataset(seed=303)
    out = fit_and_evaluate(df, seed=303)
    print(f"acc={out['accuracy']:.3f}, recall={out['recall']:.3f}, prec={out['precision']:.3f}, alert_rate={out['alert_rate']:.3f}")
