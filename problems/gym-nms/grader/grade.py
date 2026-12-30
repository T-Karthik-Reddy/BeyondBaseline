import numpy as np


def _random_boxes(rng, n):
    corner = rng.uniform(-40, 30, size=(n, 2))
    return np.hstack([corner, corner + rng.uniform(4, 30, size=(n, 2))])


def _iou(p, q):
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0) * max(h, 0)
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0


def _keep(boxes, scores, threshold, classes=None):
    kept = []
    for i in sorted(range(len(boxes)), key=lambda i: (-scores[i], i)):
        rivals = [k for k in kept if classes is None or classes[k] == classes[i]]
        if all(_iou(boxes[k], boxes[i]) <= threshold for k in rivals):
            kept.append(i)
    return kept


def _close(got, want):
    try:
        g = np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == np.shape(want) and bool(np.allclose(g, want, rtol=0, atol=1e-9))


def grade(payload: dict, seed: int = 833) -> dict:
    rng = np.random.default_rng(seed)
    a, b = _random_boxes(rng, 12), _random_boxes(rng, 9)
    boxes, scores = _random_boxes(rng, 80), rng.random(80)
    classes = rng.integers(0, 3, size=80)
    tied = np.round(scores, 1)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("iou", "IoU matrix", _close(payload.get("iou"), [[_iou(p, q) for q in b] for p in a]), "12 x 9 random boxes")
    add("iou-edge", "Boxes that do not touch, and boxes with no area",
        _close(payload.get("iou_apart"), np.eye(2)) and _close(payload.get("iou_points"), np.diag([0.0, 0.0, 1.0])),
        f"apart: {payload.get('iou_apart')}")
    got = payload.get("nms")
    add("nms", "NMS at three thresholds", got == [_keep(boxes, scores, t) for t in (0.1, 0.3, 0.6)],
        f"boxes kept: {[len(k) for k in got or []]}")
    add("chain", "A removed box cannot remove others", payload.get("chain") == [0, 2], f"kept {payload.get('chain')}")
    add("threshold", "An IoU equal to the threshold is kept", payload.get("at_threshold") == [0, 1], f"kept {payload.get('at_threshold')}")
    add("ties", "Equal scores use the lower index first", payload.get("nms_tied") == _keep(boxes, tied, 0.3), "scores rounded to 0.1")
    add("classes", "Boxes only compete within their class", payload.get("batched") == _keep(boxes, tied, 0.2, classes),
        f"{len(payload.get('batched') or [])} boxes kept over 3 classes")
    add("empty", "Zero boxes", payload.get("empty") == [[0, 9], [], []], f"got {payload.get('empty')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
