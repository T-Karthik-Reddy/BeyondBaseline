import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    sizes, labels = (90, 30, 12), (2, 5, 9)
    means, stds = rng.normal(0.0, 0.8, size=(3, 4)), rng.uniform(0.5, 2.0, size=(3, 4))
    X = np.vstack([rng.normal(means[i], stds[i], size=(n, 4)) for i, n in enumerate(sizes)])
    y = np.repeat(np.array(labels, dtype=np.intp), sizes)
    X_test = rng.normal(0.0, 1.5, size=(60, 4))
    wide = np.vstack([rng.normal(-0.3, 1.0, size=(40, 900)), rng.normal(0.3, 1.0, size=(40, 900))])
    wide_y = np.repeat(np.array([0, 1], dtype=np.intp), 40)
    return X, y, X_test, wide, wide_y, rng.normal(0.3, 1.0, size=(10, 900))


def _expected(X, y, X_test, smoothing=1e-9):
    labels = sorted(set(y.tolist()))
    scores = []
    for c in labels:
        rows = X[y == c]
        var = ((rows - rows.mean(0)) ** 2).mean(0) + smoothing
        fit = ((X_test - rows.mean(0)) ** 2 / var + np.log(2 * np.pi * var)).sum(1)
        scores.append(np.log(len(rows) / len(X)) - fit / 2)
    scores = np.array(scores).T
    return [labels[i] for i in scores.argmax(1)], scores - np.logaddexp.reduce(scores, axis=1)[:, None]


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 503) -> dict:
    X, y, X_test, wide, wide_y, wide_test = _data(seed)
    preds, log_probs = _expected(X, y, X_test)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    got = {k: payload.get(k) or {} for k in ("main", "smoothed", "constant", "wide")}
    add("preds", "Predicted labels for 3 classes of unequal size", got["main"].get("preds") == preds, f"got {str(got['main'].get('preds'))[:60]}")
    add("log-probs", "Log-probabilities, one column per class in sorted order", _close(got["main"].get("log_probs"), log_probs), "60 test rows x 3 classes")
    add("smoothing", "var_smoothing is added to every variance", _close(got["smoothed"].get("log_probs"), _expected(X, y, X_test, 0.5)[1]), "var_smoothing=0.5")
    add("constant", "A feature that never changes has no effect", _close(got["constant"].get("log_probs"), log_probs), "extra column where every value is 3.0")
    wide_preds, wide_log = _expected(wide, wide_y, wide_test)
    add("underflow", "900 features do not underflow", got["wide"].get("preds") == wide_preds and _close(got["wide"].get("log_probs"), wide_log), "10 test rows x 900 features")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
