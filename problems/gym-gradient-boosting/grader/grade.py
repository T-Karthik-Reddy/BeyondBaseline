import numpy as np


def _data(seed, n, d, step=None):
    rng = np.random.default_rng([seed, n, d])
    X = rng.normal(size=(n, d))
    if step:
        X = np.round(X / step) * step
    y = 3 * np.sin(X[:, 0]) + X[:, 1] ** 2 + rng.normal(scale=0.3, size=n) + 5
    return X, y


def _stump(X, r):
    best, n = None, len(r)
    for f in range(X.shape[1]):
        values, group = np.unique(X[:, f], return_inverse=True)
        if len(values) < 2:
            continue
        n_left = np.cumsum(np.bincount(group))[:-1]
        left = np.cumsum(np.bincount(group, weights=r))[:-1]
        right = r.sum() - left
        gain = left ** 2 / n_left + right ** 2 / (n - n_left)
        i = int(np.argmax(gain))
        if best is None or gain[i] > best[0]:
            best = (gain[i], f, (values[i] + values[i + 1]) / 2, left[i] / n_left[i], right[i] / (n - n_left[i]))
    return best[1:]


def _boost(X, y, rounds, lr, X_new):
    fitted, out = np.full(len(y), y.mean()), np.full(len(X_new), y.mean())
    for _ in range(rounds):
        f, t, left, right = _stump(X, y - fitted)
        fitted = fitted + lr * np.where(X[:, f] <= t, left, right)
        out = out + lr * np.where(X_new[:, f] <= t, left, right)
    return out


def _close(got, want, atol=1e-7):
    try:
        g = np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == np.shape(want) and bool(np.allclose(g, want, rtol=0, atol=atol))


def grade(payload: dict, seed: int = 866) -> dict:
    X, y = _data(seed, 120, 4)
    Xr, yr = _data(seed, 150, 3, step=0.5)
    X_new, _ = _data(seed, 60, 4)
    Xr_new, _ = _data(seed, 61, 3, step=0.5)
    X_big, y_big = _data(seed, 1500, 8)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("stump", "Best split on continuous features", _close(payload.get("stump"), _stump(X, y)), f"got {payload.get('stump')}")
    add("repeated", "Equal values are never separated", _close(payload.get("stump_repeated"), _stump(Xr, yr)),
        f"got {payload.get('stump_repeated')}")
    flat, mean = payload.get("stump_constant") or [], float(y[:20].mean())
    add("constant", "Constant features fall back to the mean",
        len(flat) == 4 and flat[:2] == [0, "inf"] and _close(flat[2:], [mean, mean]) and _close(payload.get("constant"), [mean] * 4),
        f"stump: {flat}")
    add("start", "Zero rounds predict the mean", _close(payload.get("no_rounds"), [float(y.mean())] * 60), "60 new rows")
    add("one-round", "One round uses the learning rate", _close(payload.get("one_round"), _boost(X, y, 1, 0.3, X_new)), "60 new rows")
    add("boosted", "25 rounds on new rows",
        _close(payload.get("boosted"), _boost(X, y, 25, 0.2, X_new)) and _close(payload.get("boosted_repeated"), _boost(Xr, yr, 25, 0.2, Xr_new)),
        "continuous and repeated features")
    big = _boost(X_big, y_big, 60, 0.2, X_big)[:200]
    add("large", "1,500 rows and 60 rounds", _close(payload.get("large"), big, atol=1e-6), "within the time limit")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
