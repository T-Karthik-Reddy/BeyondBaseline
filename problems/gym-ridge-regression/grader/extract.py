import json
import numpy as np
import solution


def run_extract(seed: int = 501):
    rng = np.random.default_rng(seed)
    X = rng.normal(5.0, 2.0, size=(120, 4))
    X[:, 3] = 0.98 * X[:, 0] + rng.normal(0.0, 0.05, size=120)
    true_w = np.array([2.0, -1.5, 0.7, 0.5])
    y = X @ true_w + 12.0 + rng.normal(0.0, 0.3, size=120)
    w, b = solution.fit_ridge(X, y, alpha=10.0)
    w0, b0 = solution.fit_ridge(X, y, alpha=1000.0)
    return {
        "w": np.asarray(w, dtype=np.float64).tolist(),
        "b": float(b),
        "w_heavy_norm": float(np.linalg.norm(w0)),
        "b_heavy": float(b0),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
