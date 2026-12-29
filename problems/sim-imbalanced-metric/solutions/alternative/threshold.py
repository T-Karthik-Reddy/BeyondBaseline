import numpy as np


def select_threshold(y_true: np.ndarray, probs: np.ndarray, max_alert_rate: float = 0.08) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)

    order = np.argsort(-p)
    p_sorted = p[order]
    y_sorted = y[order]

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    total_pos = max(1, int(np.sum(y)))
    n = len(y)

    max_alerts = max(1, int(np.floor(max_alert_rate * n)))
    tp_cap = tp[:max_alerts]
    fp_cap = fp[:max_alerts]

    precision = tp_cap / np.maximum(1, tp_cap + fp_cap)
    recall = tp_cap / total_pos
    beta2 = 1.2 ** 2
    denom = beta2 * precision + recall
    f_beta = np.where(denom > 0, (1.0 + beta2) * precision * recall / denom, 0.0)

    best_k = int(np.argmax(f_beta))
    return float(p_sorted[best_k])
