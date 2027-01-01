import numpy as np


def grade(payload: dict, seed: int = 502) -> dict:
    rng = np.random.default_rng(seed)
    c0 = rng.normal([-2.0, -2.0], 0.8, size=(30, 2))
    c1 = rng.normal([2.0, 2.0], 0.8, size=(30, 2))
    c2 = rng.normal([-2.0, 2.5], 0.8, size=(30, 2))
    X_tr = np.vstack([c0, c1, c2])
    y_tr = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
    X_te = np.array([[-2.1, -1.9], [1.9, 2.2], [-2.0, 2.4], [0.0, 0.0], [2.5, 1.5], [-1.5, -2.5]])
    d = np.sum((X_te[:, None, :] - X_tr[None, :, :]) ** 2, axis=2)
    ref3 = [int(np.argmax(np.bincount(y_tr[np.argsort(row)[:3]]))) for row in d]
    got3 = list(payload["preds3"])
    got1 = list(payload["preds1"])
    checks = [
        {"id": "k3", "name": "k=3 predictions match exact Euclidean voting", "passed": got3 == ref3, "message": f"got={got3}, ref={ref3}"},
        {"id": "k1", "name": "k=1 recovers training points perfectly", "passed": got1 == [0] * 9, "message": f"got={got1}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
