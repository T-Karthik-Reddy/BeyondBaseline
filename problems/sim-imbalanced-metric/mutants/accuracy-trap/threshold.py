import numpy as np


def select_threshold(y_true: np.ndarray, probs: np.ndarray, max_alert_rate: float = 0.08) -> float:
    _ = (y_true, max_alert_rate)
    p_arr = np.asarray(probs, dtype=np.float64)
    # MUTANT (accuracy-trap): naive high-confidence threshold maximizing raw accuracy on 98:2 data
    return float(max(0.92, np.quantile(p_arr, 0.995)))
