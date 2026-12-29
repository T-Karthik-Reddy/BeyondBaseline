from collections import deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from encoder import OnlineCategoryEncoder
from monitor import DriftMonitor

NUMERIC_COLS = ["amount", "account_age_days", "velocity_1h"]


class RiskServingPipeline:
    """Mutant: fails to trigger drift fallback when max_psi exceeds psi_threshold."""

    def __init__(self, psi_threshold: float = 0.25, max_state_size: int = 64):
        self.psi_threshold = float(psi_threshold)
        self.max_state_size = max(1, int(max_state_size))
        self.encoder = OnlineCategoryEncoder(max_state_size=self.max_state_size)
        self.monitors: dict[str, DriftMonitor] = {}
        self.medians: dict[str, float] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=500, random_state=1111)
        self.state: deque = deque(maxlen=self.max_state_size)

    def _build_features(self, df: pd.DataFrame, clip_bounds: bool = False) -> np.ndarray:
        num_parts = []
        for col in NUMERIC_COLS:
            vals = df[col].to_numpy(dtype=np.float64, copy=True)
            med = self.medians.get(col, 0.0)
            vals = np.where(np.isfinite(vals), vals, med)
            if clip_bounds and col in self.bounds:
                lo, hi = self.bounds[col]
                vals = np.clip(vals, lo, hi)
            num_parts.append(vals)

        cat_idx = self.encoder.transform(df["merchant_cat"].tolist())
        one_hot = np.zeros((len(df), self.encoder.num_classes), dtype=np.float64)
        one_hot[np.arange(len(df)), cat_idx] = 1.0
        X_num = np.column_stack(num_parts)
        return np.hstack([X_num, one_hot])

    def fit(self, ref_df: pd.DataFrame) -> "RiskServingPipeline":
        for col in NUMERIC_COLS:
            arr = ref_df[col].to_numpy(dtype=np.float64)
            clean = arr[np.isfinite(arr)]
            self.medians[col] = float(np.median(clean))
            self.bounds[col] = (float(np.percentile(clean, 1)), float(np.percentile(clean, 99)))
            mon = DriftMonitor(n_bins=10)
            mon.fit(arr)
            self.monitors[col] = mon

        X_raw = self._build_features(ref_df, clip_bounds=False)
        X_scaled = self.scaler.fit_transform(X_raw)
        y = ref_df["risk_label"].to_numpy(dtype=np.int64)
        self.model.fit(X_scaled, y)
        return self

    def predict_batch(self, batch_df: pd.DataFrame) -> dict:
        psi_scores = {
            col: self.monitors[col].compute_psi(batch_df[col].to_numpy(dtype=np.float64))
            for col in NUMERIC_COLS
        }
        max_psi = max(psi_scores.values()) if psi_scores else 0.0
        fallback_triggered = False
        decision_threshold = 0.50

        X_raw = self._build_features(batch_df, clip_bounds=False)
        X_scaled = self.scaler.transform(X_raw)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        preds = (probs >= decision_threshold).astype(np.int64)
        self.state.append({"max_psi": max_psi, "fallback": fallback_triggered})

        return {
            "probs": probs,
            "preds": preds,
            "max_psi": float(max_psi),
            "psi_by_feature": psi_scores,
            "fallback_triggered": fallback_triggered,
            "review_rate": float(np.mean(preds)),
        }
