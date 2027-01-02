import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.2, size=(4, 3))
    # np.intp, because np.bincount rejects int64 labels in the browser's 32-bit Python.
    y = rng.integers(0, 4, size=120).astype(np.intp)
    return centers[y] + rng.normal(size=(120, 3)), y, rng.normal(0.0, 1.6, size=(50, 3))


def run_extract(seed: int = 502):
    X, y, X_test = _data(seed)
    out = {f"k{k}": np.asarray(solution.knn_predict(X, y, X_test, k=k)).tolist() for k in (1, 3, 4, 15)}
    out["train"] = np.asarray(solution.knn_predict(X, y, X, k=1)).tolist()
    # Two votes each for classes 3 and 1, with class 3 closer.
    line, labels = np.array([[1.0], [2.0], [3.0], [4.0], [50.0]]), np.array([3, 3, 1, 1, 0], dtype=np.intp)
    out["tie"] = np.asarray(solution.knn_predict(line, labels, np.array([[0.0]]), k=4)).tolist()
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
