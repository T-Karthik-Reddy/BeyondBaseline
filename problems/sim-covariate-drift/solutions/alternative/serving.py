from collections import deque
import numpy as np
import pandas as pd

from encoder import OnlineCategoryEncoder
from monitor import DriftMonitor

NUMERIC_COLS = ["amount", "account_age_days", "velocity_1h"]


class _RobustScaler:
    def fit(self, X: np.ndarray) -> "_RobustScaler":
        X = np.asarray(X, dtype=np.float64)
        self.center_ = np.median(X, axis=0)
        q75 = np.quantile(X, 0.75, axis=0)
        q25 = np.quantile(X, 0.25, axis=0)
        iqr = q75 - q25
        self.scale_ = np.where(iqr > 1e-12, iqr, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.center_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


class _LogisticRegression:
    def __init__(self, C: float = 1.0, max_iter: int = 50):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.theta_ = None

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


class RiskServingPipeline:
    """Alternative valid pipeline using RobustScaler + numpy clipping + bounded summary deque."""

    def __init__(self, psi_threshold: float = 0.25, max_state_size: int = 64):
        self.psi_threshold = float(psi_threshold)
        self.max_state_size = max(1, int(max_state_size))
        self.encoder = OnlineCategoryEncoder(max_state_size=self.max_state_size)
        self.monitors: dict[str, DriftMonitor] = {}
        self.medians: dict[str, float] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        self.scaler = _RobustScaler()
        self.model = _LogisticRegression(C=1.0, max_iter=50)
        self.state: deque = deque(maxlen=self.max_state_size)

    def _featurize(self, df: pd.DataFrame, clamp: bool) -> np.ndarray:
        cols = []
        for col in NUMERIC_COLS:
            arr = df[col].to_numpy(dtype=np.float64, copy=True)
            arr = np.nan_to_num(arr, nan=self.medians.get(col, 0.0), posinf=self.bounds[col][1], neginf=self.bounds[col][0])
            if clamp:
                lo, hi = self.bounds[col]
                arr = np.clip(arr, lo, hi)
            cols.append(arr)
        cat_idx = self.encoder.transform(df["merchant_cat"])
        cat_ohe = np.eye(self.encoder.num_classes, dtype=np.float64)[cat_idx]
        return np.hstack([np.column_stack(cols), cat_ohe])

    def fit(self, ref_df: pd.DataFrame) -> "RiskServingPipeline":
        for col in NUMERIC_COLS:
            arr = ref_df[col].to_numpy(dtype=np.float64)
            clean = arr[np.isfinite(arr)]
            self.medians[col] = float(np.median(clean))
            self.bounds[col] = (float(np.quantile(clean, 0.01)), float(np.quantile(clean, 0.99)))
            self.monitors[col] = DriftMonitor(n_bins=10).fit(arr)

        X_scaled = self.scaler.fit_transform(self._featurize(ref_df, clamp=False))
        self.model.fit(X_scaled, ref_df["risk_label"].to_numpy(dtype=np.int64))
        return self

    def predict_batch(self, batch_df: pd.DataFrame) -> dict:
        psis = {
            col: self.monitors[col].compute_psi(batch_df[col].to_numpy(dtype=np.float64))
            for col in NUMERIC_COLS
        }
        max_psi = max(psis.values()) if psis else 0.0
        drifted = max_psi > self.psi_threshold
        thresh = 0.28 if drifted else 0.50

        X_scaled = self.scaler.transform(self._featurize(batch_df, clamp=drifted))
        probs = self.model.predict_proba(X_scaled)[:, 1]
        preds = (probs >= thresh).astype(np.int64)
        self.state.append((round(max_psi, 4), drifted))

        return {
            "probs": probs,
            "preds": preds,
            "max_psi": float(max_psi),
            "psi_by_feature": psis,
            "fallback_triggered": bool(drifted),
            "review_rate": float(preds.mean()),
        }
