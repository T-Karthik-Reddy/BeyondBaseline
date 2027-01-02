import json
import numpy as np
import solution


def _boxes(rng, n):
    corner = rng.uniform(-30, 20, size=(n, 2))
    return np.hstack([corner, corner + rng.uniform(3, 30, size=(n, 2))])


def _run(a, b):
    return np.asarray(solution.iou_matrix(a, b), dtype=np.float64).tolist()


def run_extract(seed: int = 601):
    rng = np.random.default_rng(seed)
    special = np.array([[0, 0, 4, 2], [4, 0, 6, 2], [1, 0, 3, 1], [9, 9, 10, 10], [5, 5, 5, 5]], dtype=float)
    return {
        "random": _run(_boxes(rng, 12), _boxes(rng, 9)),
        "special": _run(special, special),
        "empty": list(np.asarray(solution.iou_matrix(np.zeros((0, 4)), special)).shape),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
