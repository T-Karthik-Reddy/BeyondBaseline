import numpy as np


def _ref_steps():
    lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
    p = np.array([2.0, -3.0, 0.5], dtype=np.float64)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    outs = []
    for t, g in enumerate([np.array([0.4, -1.2, 0.0]), np.array([0.2, -0.5, 0.8])], start=1):
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        p = p - lr * (m / (1.0 - b1 ** t)) / (np.sqrt(v / (1.0 - b2 ** t)) + eps)
        outs.append(p.copy())
    return outs


def grade(payload: dict, seed: int = 405) -> dict:
    e1, e2 = _ref_steps()
    target = np.array([1.5, -2.0, 3.0], dtype=np.float64)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    p1 = np.asarray(payload["p1"], dtype=np.float64)
    p2 = np.asarray(payload["p2"], dtype=np.float64)
    s1_ok = p1.shape == e1.shape and np.allclose(p1, e1, atol=1e-8)
    s2_ok = p2.shape == e2.shape and np.allclose(p2, e2, atol=1e-8)
    add("step-1", "Step 1 exact (bias correction + zero grad)", s1_ok, f"max err {float(np.max(np.abs(p1 - e1))):.2e}" if p1.shape == e1.shape else "shape mismatch")
    add("step-2", "Step 2 exact (moment accumulation)", s2_ok, f"max err {float(np.max(np.abs(p2 - e2))):.2e}" if p2.shape == e2.shape else "shape mismatch")
    add("immutable", "Does not mutate caller params array", bool(payload["not_mutated"]), "caller array preserved" if payload["not_mutated"] else "input mutated in place")

    fx = np.asarray(payload["final_x"], dtype=np.float64)
    conv_ok = fx.shape == target.shape and np.allclose(fx, target, atol=0.02)
    add("converge", "Minimizes quadratic objective within 0.02", conv_ok, f"max err {float(np.max(np.abs(fx - target))):.4f}" if fx.shape == target.shape else "shape mismatch")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
