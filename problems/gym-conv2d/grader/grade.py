import numpy as np

CASES = {
    "basic": dict(x=(1, 1, 5, 5), w=(1, 1, 3, 3), stride=1, pad=0),
    "channels": dict(x=(2, 3, 6, 5), w=(4, 3, 3, 2), stride=1, pad=0),
    "padded": dict(x=(2, 2, 5, 5), w=(3, 2, 3, 3), stride=1, pad=1),
    "strided": dict(x=(2, 2, 6, 8), w=(2, 2, 3, 3), stride=2, pad=0),
    "mixed": dict(x=(2, 2, 7, 6), w=(3, 2, 3, 2), stride=3, pad=2),
}


def _arrays(seed, index, case):
    rng = np.random.default_rng([seed, index])
    x, w = rng.normal(size=case["x"]), rng.normal(size=case["w"])
    return x, w, rng.normal(size=case["w"][0]), rng


def _forward(x, w, b, s, p):
    xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    kh, kw = w.shape[2:]
    oh, ow = (xp.shape[2] - kh) // s + 1, (xp.shape[3] - kw) // s + 1
    out = np.zeros((x.shape[0], w.shape[0], oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = xp[:, :, i * s:i * s + kh, j * s:j * s + kw]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def _numeric(loss, value):
    """The loss is linear in each input, so a central difference is exact up to rounding."""
    grad = np.zeros_like(value)
    for i in np.ndindex(value.shape):
        old = value[i]
        value[i] = old + 0.5
        up = loss()
        value[i] = old - 0.5
        grad[i] = up - loss()
        value[i] = old
    return grad


def _close(got, want):
    try:
        g = np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == want.shape and bool(np.allclose(g, want, rtol=0, atol=1e-8))


def grade(payload: dict, seed: int = 822) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    ok = {}
    for index, (name, case) in enumerate(CASES.items()):
        x, w, b, rng = _arrays(seed, index, case)
        s, p = case["stride"], case["pad"]
        y = _forward(x, w, b, s, p)
        grad = rng.normal(size=y.shape)

        def loss():
            return float(np.sum(_forward(x, w, b, s, p) * grad))

        got = payload.get(name) or {}
        want = {"y": y, "dx": _numeric(loss, x), "dw": _numeric(loss, w), "db": _numeric(loss, b)}
        ok[name] = {k: _close(got.get(k), v) for k, v in want.items()}

    def cases(cid, label, names, keys):
        wrong = [f"{n} ({k})" for n in names for k in keys if not ok[n][k]]
        add(cid, label, not wrong, "matches" if not wrong else "wrong: " + ", ".join(wrong))

    cases("forward", "Forward pass, stride 1", ["basic", "channels"], ["y"])
    cases("forward-pad-stride", "Forward pass with padding and stride", ["padded", "strided", "mixed"], ["y"])
    cases("grad-bias", "Bias gradient", list(CASES), ["db"])
    cases("grad-filter", "Filter gradient", list(CASES), ["dw"])
    cases("grad-input", "Input gradient, stride 1", ["basic", "channels", "padded"], ["dx"])
    cases("grad-input-stride", "Input gradient when the stride skips pixels", ["strided", "mixed"], ["dx"])

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
