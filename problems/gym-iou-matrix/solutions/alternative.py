import numpy as np


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    n, m = len(boxes_a), len(boxes_b)
    out = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        for j in range(m):
            a, b = boxes_a[i], boxes_b[j]
            iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = iw * ih
            aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
            ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            u = aa + ab - inter
            out[i, j] = inter / u if u > 0 else 0.0
    return out
