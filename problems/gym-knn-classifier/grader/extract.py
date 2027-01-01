import json
import numpy as np
import solution


def run_extract(seed: int = 502):
    rng = np.random.default_rng(seed)
    c0 = rng.normal([-2.0, -2.0], 0.8, size=(30, 2))
    c1 = rng.normal([2.0, 2.0], 0.8, size=(30, 2))
    c2 = rng.normal([-2.0, 2.5], 0.8, size=(30, 2))
    X_tr = np.vstack([c0, c1, c2])
    y_tr = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
    X_te = np.array([[-2.1, -1.9], [1.9, 2.2], [-2.0, 2.4], [0.0, 0.0], [2.5, 1.5], [-1.5, -2.5]])
    preds3 = solution.knn_predict(X_tr, y_tr, X_te, k=3)
    preds1 = solution.knn_predict(X_tr, y_tr, X_tr[:9], k=1)
    return {"preds3": np.asarray(preds3).tolist(), "preds1": np.asarray(preds1).tolist()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
