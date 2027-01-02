import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(5.0, 2.0, size=(120, 4))
    X[:, 3] = 0.98 * X[:, 0] + rng.normal(0.0, 0.05, size=120)
    y = X @ np.array([2.0, -1.5, 0.7, 0.5]) + 12.0 + rng.normal(0.0, 0.3, size=120)
    wide = rng.normal(1.0, 1.0, size=(6, 10))
    wide[:, 9] = wide[:, 0]
    return X, y, wide, rng.normal(3.0, 1.0, size=6)


def _expected(X, y, alpha):
    """Ridge as ordinary least squares with sqrt(alpha) * I added as extra rows."""
    d = X.shape[1]
    rows = np.vstack([X - X.mean(0), np.sqrt(alpha) * np.eye(d)])
    w = np.linalg.lstsq(rows, np.concatenate([y - y.mean(), np.zeros(d)]), rcond=None)[0]
    return w, float(y.mean() - X.mean(0) @ w)


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 501) -> dict:
    X, y, wide, wide_y = _data(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def parts(case, *args):
        got, (w, b) = payload.get(case) or {}, _expected(*args)
        return _close(got.get("w"), w, 1e-5), _close(got.get("b"), b, 1e-5), f"b={got.get('b')}, expected {b:.5f}"

    w_ok, b_ok, message = parts("main", X, y, 10.0)
    add("w", "Weights with two nearly identical features", w_ok, "alpha=10")
    add("b", "Intercept", b_ok, message)
    w_ok, b_ok, message = parts("heavy", X, y, 1e6)
    add("heavy", "A huge alpha shrinks the weights but not the intercept", w_ok and b_ok, message)
    w_ok, b_ok, message = parts("none", X[:, :3], y, 0.0)
    add("none", "alpha=0 is ordinary least squares", w_ok and b_ok, message)
    w_ok, b_ok, message = parts("wide", wide, wide_y, 0.5)
    add("wide", "More features than rows, with a repeated column", w_ok and b_ok, message)

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
