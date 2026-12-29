import numpy as np
from sklearn.metrics import accuracy_score


def select_threshold(y_true: np.ndarray, probs: np.ndarray, max_alert_rate: float = 0.08) -> float:
    _ = max_alert_rate
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)

    # BUG (accuracy-trap): optimizes raw accuracy on 98:2 imbalanced labels!
    best_t = 0.999
    best_acc = -1.0
    for t in np.linspace(0.1, 0.999, 90):
        preds = (p_arr >= t).astype(np.int64)
        acc = float(accuracy_score(y_arr, preds))
        if acc >= best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t
