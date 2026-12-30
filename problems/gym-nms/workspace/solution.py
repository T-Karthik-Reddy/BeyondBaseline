import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and every box in b (M, 4)."""
    # TODO
    return np.zeros((len(a), len(b)))


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Indices of the kept boxes, highest score first."""
    # TODO
    return np.argsort(-scores)


def batched_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float) -> np.ndarray:
    """NMS where boxes only compete with boxes of the same class."""
    # TODO
    return nms(boxes, scores, iou_threshold)
