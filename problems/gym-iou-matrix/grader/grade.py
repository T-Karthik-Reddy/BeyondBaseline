import numpy as np


def _boxes(rng, n):
    corner = rng.uniform(-30, 20, size=(n, 2))
    return np.hstack([corner, corner + rng.uniform(3, 30, size=(n, 2))])


def _iou(p, q):
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0) * max(h, 0)
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 601) -> dict:
    rng = np.random.default_rng(seed)
    a, b = _boxes(rng, 12), _boxes(rng, 9)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("random", "IoU of 12 x 9 random boxes", _close(payload.get("random"), [[_iou(p, q) for q in b] for p in a]), "rows follow boxes_a, columns follow boxes_b")
    # Boxes: wide, touching its right side, inside it, far away, and a single point.
    want = np.eye(5)
    want[0, 2] = want[2, 0] = 0.25
    want[4, 4] = 0.0
    add("special", "Touching, nested, distant and zero-area boxes", _close(payload.get("special"), want), f"got {payload.get('special')}")
    add("empty", "No boxes gives an empty (0, M) matrix", payload.get("empty") == [0, 5], f"shape {payload.get('empty')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
