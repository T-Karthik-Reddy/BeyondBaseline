import numpy as np


def roc_auc(y_true, scores):
    """Trapezoid area under the ROC curve, with one point per distinct score."""
    y, s = np.asarray(y_true, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    if y.sum() in (0, len(y)):
        raise ValueError("one class only")
    order = np.argsort(-s)
    y, s = y[order], s[order]
    last = np.append(s[1:] != s[:-1], True)
    tpr = np.append(0.0, np.cumsum(y)[last] / y.sum())
    fpr = np.append(0.0, np.cumsum(1 - y)[last] / (len(y) - y.sum()))
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def average_precision(y_true, scores):
    rows = sorted(zip(np.asarray(scores).tolist(), np.asarray(y_true).tolist()), reverse=True)
    positives = sum(label for _, label in rows)
    if not positives:
        raise ValueError("no positives")
    total = tp = before = 0
    area = 0.0
    for i, (score, label) in enumerate(rows):
        total += 1
        tp += label
        if i + 1 == len(rows) or rows[i + 1][0] != score:
            area += (tp - before) / positives * tp / total
            before = tp
    return float(area)
