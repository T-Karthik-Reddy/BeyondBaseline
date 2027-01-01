import numpy as np


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    # TODO: Return (len(boxes_a), len(boxes_b)) pairwise IoU matrix
    return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
