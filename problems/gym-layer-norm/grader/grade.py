import numpy as np


def _ref(x, g, b, eps=1e-5):
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.var(x, axis=-1, keepdims=True)
    return g * (x - m) / np.sqrt(v + eps) + b


def grade(payload: dict, seed: int = 303) -> dict:
    rng = np.random.default_rng(seed)
    x2 = rng.normal(3.0, 5.0, size=(4, 8))
    x3 = rng.normal(-2.0, 1.5, size=(2, 5, 6))
    g2 = rng.uniform(0.5, 2.0, size=(8,))
    b2 = rng.normal(0.0, 1.0, size=(8,))
    g3 = np.ones((6,), dtype=np.float64)
    b3 = np.zeros((6,), dtype=np.float64)
    e2 = _ref(x2, g2, b2, 1e-5)
    e3 = _ref(x3, g3, b3, 1e-5)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    y2 = np.asarray(payload["y2"], dtype=np.float64)
    ok2 = y2.shape == e2.shape and np.allclose(y2, e2, atol=1e-8)
    add("ln-2d", "2D LayerNorm with affine params", ok2, f"max err {float(np.max(np.abs(y2 - e2))):.2e}" if y2.shape == e2.shape else "shape mismatch")

    y3 = np.asarray(payload["y3"], dtype=np.float64)
    stats_ok = (
        y3.shape == e3.shape
        and np.allclose(np.mean(y3, axis=-1), 0.0, atol=1e-7)
        and np.allclose(np.var(y3, axis=-1), 1.0, atol=1e-4)
        and np.allclose(y3, e3, atol=1e-8)
    )
    add("ln-3d", "3D token-wise zero mean / unit var", stats_ok, "exact per-token stats" if stats_ok else "mean/var or shape mismatch")

    y3s = np.asarray(payload["y3_shifted"], dtype=np.float64)
    shift_ok = y3s.shape == y3.shape and np.allclose(y3, y3s, atol=1e-7)
    add("ln-shift", "Per-token shift invariance", shift_ok, f"max diff {float(np.max(np.abs(y3 - y3s))):.2e}" if y3s.shape == y3.shape else "shape mismatch")

    yc = np.asarray(payload["y_const"], dtype=np.float64)
    const_ok = yc.shape == (3, 6) and np.all(np.isfinite(yc)) and np.allclose(yc, -1.0, atol=1e-8)
    add("ln-zero-var", "Constant input (zero variance) guard", const_ok, "returns beta cleanly without NaN" if const_ok else "NaN/wrong value on constant vector")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count, "checks_total": len(checks)},
    }
