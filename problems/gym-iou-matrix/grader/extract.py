import json, numpy as np, solution


def run_extract(seed: int = 601):
    a = np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 10.0, 12.0, 12.0]])
    b = np.array([[1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 2.0, 2.0], [5.0, 5.0, 5.0, 5.0]])
    return {"iou": np.asarray(solution.iou_matrix(a, b), dtype=np.float64).tolist()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
