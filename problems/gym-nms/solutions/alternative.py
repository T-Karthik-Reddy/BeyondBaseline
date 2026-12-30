import numpy as np


def _iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0])
    h = min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0


def box_iou(a, b):
    a, b = np.asarray(a, dtype=float).tolist(), np.asarray(b, dtype=float).tolist()
    return np.array([[_iou(p, q) for q in b] for p in a], dtype=float).reshape(len(a), len(b))


def batched_nms(boxes, scores, classes, iou_threshold):
    rows, labels = np.asarray(boxes, dtype=float).tolist(), np.asarray(classes).tolist()
    keep = []
    for i in sorted(range(len(rows)), key=lambda i: (-float(scores[i]), i)):
        if all(labels[i] != labels[k] or _iou(rows[k], rows[i]) <= iou_threshold for k in keep):
            keep.append(i)
    return np.array(keep, dtype=int)


def nms(boxes, scores, iou_threshold):
    return batched_nms(boxes, scores, np.zeros(len(boxes), dtype=int), iou_threshold)
