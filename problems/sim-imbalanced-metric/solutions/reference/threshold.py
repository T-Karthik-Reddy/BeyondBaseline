import numpy as np
from sklearn.metrics import f1_score


def select_threshold(y_true: np.ndarray, probs: np.ndarray, max_alert_rate: float = 0.08) -> float:
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)

    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.05, 0.99, 189),
                np.quantile(p_arr, np.linspace(0.80, 0.995, 60)),
            ]
        )
    )

    best_t = float(np.quantile(p_arr, max(0.0, 1.0 - max_alert_rate)))
    best_f1 = -1.0
    for t in candidates:
        preds = (p_arr >= t).astype(np.int64)
        alert_rate = float(np.mean(preds))
        if alert_rate > max_alert_rate or alert_rate == 0.0:
            continue
        f1 = float(f1_score(y_arr, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t
