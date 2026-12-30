import json
import numpy as np
import solution


def _random_boxes(rng, n):
    corner = rng.uniform(-40, 30, size=(n, 2))
    return np.hstack([corner, corner + rng.uniform(4, 30, size=(n, 2))])


def _ints(values):
    return [int(v) for v in np.asarray(values).ravel()]


def run_extract(seed: int = 833):
    rng = np.random.default_rng(seed)
    a, b = _random_boxes(rng, 12), _random_boxes(rng, 9)
    boxes, scores = _random_boxes(rng, 80), rng.random(80)
    classes = rng.integers(0, 3, size=80)
    tied = np.round(scores, 1)
    chain = np.array([[0, 0, 10, 10], [4, 0, 14, 10], [8, 0, 18, 10]], dtype=float)
    edge = np.array([[0, 0, 2, 2], [0, 0, 2, 1]], dtype=float)
    points = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 2, 2]], dtype=float)
    apart = np.array([[0, 0, 1, 1], [5, 5, 6, 6]], dtype=float)
    none, no_scores = np.zeros((0, 4)), np.zeros(0)
    down = np.array([0.9, 0.8, 0.7])
    return {
        "iou": np.asarray(solution.box_iou(a, b), dtype=np.float64).tolist(),
        "iou_points": np.asarray(solution.box_iou(points, points), dtype=np.float64).tolist(),
        "iou_apart": np.asarray(solution.box_iou(apart, apart), dtype=np.float64).tolist(),
        "nms": [_ints(solution.nms(boxes, scores, t)) for t in (0.1, 0.3, 0.6)],
        "nms_tied": _ints(solution.nms(boxes, tied, 0.3)),
        "chain": _ints(solution.nms(chain, down, 0.3)),
        "at_threshold": _ints(solution.nms(edge, down[:2], 0.5)),
        "batched": _ints(solution.batched_nms(boxes, tied, classes, 0.2)),
        "empty": [
            list(np.asarray(solution.box_iou(none, b)).shape),
            _ints(solution.nms(none, no_scores, 0.5)),
            _ints(solution.batched_nms(none, no_scores, no_scores.astype(int), 0.5)),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
