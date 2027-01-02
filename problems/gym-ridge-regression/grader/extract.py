import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(5.0, 2.0, size=(120, 4))
    X[:, 3] = 0.98 * X[:, 0] + rng.normal(0.0, 0.05, size=120)
    y = X @ np.array([2.0, -1.5, 0.7, 0.5]) + 12.0 + rng.normal(0.0, 0.3, size=120)
    wide = rng.normal(1.0, 1.0, size=(6, 10))
    wide[:, 9] = wide[:, 0]
    return X, y, wide, rng.normal(3.0, 1.0, size=6)


def run_extract(seed: int = 501):
    X, y, wide, wide_y = _data(seed)

    def fit(features, target, alpha):
        w, b = solution.fit_ridge(features, target, alpha)
        return {"w": np.asarray(w, dtype=np.float64).tolist(), "b": float(b)}

    return {
        "main": fit(X, y, 10.0),
        "heavy": fit(X, y, 1e6),
        "none": fit(X[:, :3], y, 0.0),
        "wide": fit(wide, wide_y, 0.5),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
