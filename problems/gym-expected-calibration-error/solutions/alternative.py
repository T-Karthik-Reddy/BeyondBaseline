import numpy as np


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> dict:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    brier = float(np.dot(p - y, p - y) / len(y))
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(p[m].mean() - y[m].mean())
    return {"brier": brier, "ece": float(ece)}
