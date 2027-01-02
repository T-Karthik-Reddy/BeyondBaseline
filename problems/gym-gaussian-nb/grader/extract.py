import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    # Unequal class sizes and spreads, so the prior and every variance matter.
    sizes, labels = (90, 30, 12), (2, 5, 9)
    means, stds = rng.normal(0.0, 0.8, size=(3, 4)), rng.uniform(0.5, 2.0, size=(3, 4))
    X = np.vstack([rng.normal(means[i], stds[i], size=(n, 4)) for i, n in enumerate(sizes)])
    y = np.repeat(np.array(labels, dtype=np.intp), sizes)
    X_test = rng.normal(0.0, 1.5, size=(60, 4))
    wide = np.vstack([rng.normal(-0.3, 1.0, size=(40, 900)), rng.normal(0.3, 1.0, size=(40, 900))])
    wide_y = np.repeat(np.array([0, 1], dtype=np.intp), 40)
    return X, y, X_test, wide, wide_y, rng.normal(0.3, 1.0, size=(10, 900))


def _run(*args, **kwargs):
    preds, log_probs = solution.gaussian_nb_predict(*args, **kwargs)
    return {"preds": np.asarray(preds).tolist(), "log_probs": np.asarray(log_probs, dtype=np.float64).tolist()}


def run_extract(seed: int = 503):
    X, y, X_test, wide, wide_y, wide_test = _data(seed)
    order = np.random.default_rng(seed + 1).permutation(len(y))
    constant = np.ones((len(X), 1)) * 3.0
    return {
        "main": _run(X[order], y[order], X_test),
        "smoothed": _run(X, y, X_test, var_smoothing=0.5),
        "constant": _run(np.hstack([X, constant]), y, np.hstack([X_test, constant[:60]])),
        "wide": _run(wide, wide_y, wide_test),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
