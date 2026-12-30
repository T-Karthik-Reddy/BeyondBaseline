import json
import numpy as np
import solution


def _data(seed, n, d, step=None):
    rng = np.random.default_rng([seed, n, d])
    X = rng.normal(size=(n, d))
    if step:
        X = np.round(X / step) * step
    y = 3 * np.sin(X[:, 0]) + X[:, 1] ** 2 + rng.normal(scale=0.3, size=n) + 5
    return X, y


def _stump(X, r):
    f, t, left, right = solution.fit_stump(X, r)
    return [int(f), float(t) if np.isfinite(t) else "inf", float(left), float(right)]


def _predict(X, y, rounds, lr, X_new):
    return np.asarray(solution.predict(solution.fit_boosting(X, y, rounds, lr), X_new), dtype=np.float64).tolist()


def run_extract(seed: int = 866):
    X, y = _data(seed, 120, 4)
    Xr, yr = _data(seed, 150, 3, step=0.5)
    X_new, _ = _data(seed, 60, 4)
    Xr_new, _ = _data(seed, 61, 3, step=0.5)
    X_big, y_big = _data(seed, 1500, 8)
    same = np.ones((20, 2))
    return {
        "stump": _stump(X, y),
        "stump_repeated": _stump(Xr, yr),
        "stump_constant": _stump(same, y[:20]),
        "no_rounds": _predict(X, y, 0, 0.1, X_new),
        "one_round": _predict(X, y, 1, 0.3, X_new),
        "boosted": _predict(X, y, 25, 0.2, X_new),
        "boosted_repeated": _predict(Xr, yr, 25, 0.2, Xr_new),
        "constant": _predict(same, y[:20], 3, 0.5, same[:4]),
        "large": _predict(X_big, y_big, 60, 0.2, X_big)[:200],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
