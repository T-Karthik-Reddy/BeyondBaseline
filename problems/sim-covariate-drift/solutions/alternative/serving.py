from collections import deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler

from encoder import OnlineCategoryEncoder
from monitor import DriftMonitor

NUMERIC_COLS = ["amount", "account_age_days", "velocity_1h"]


class RiskServingPipeline:
    """Alternative valid pipeline using RobustScaler + numpy clipping + bounded summary deque."""

    def __init__(self, psi_threshold: float = 0.25, max_state_size: int = 64):
        self.psi_threshold = float(psi_threshold)
        self.max_state_size = max(1, int(max_state_size))
        self.encoder = OnlineCategoryEncoder(max_state_size=self.max_state_size)
        self.monitors: dict[str, DriftMonitor] = {}
        self.medians: dict[str, float] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        self.scaler = RobustScaler()
        self.model = LogisticRegression(max_iter=500, random_state=1111)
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
