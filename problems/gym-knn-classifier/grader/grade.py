import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.2, size=(4, 3))
    y = rng.integers(0, 4, size=120).astype(np.intp)
    return centers[y] + rng.normal(size=(120, 3)), y, rng.normal(0.0, 1.6, size=(50, 3))


def _vote(X, y, point, k):
    nearest = sorted(range(len(X)), key=lambda i: float(((X[i] - point) ** 2).sum()))[:k]
    votes = [int(y[i]) for i in nearest]
    return min(set(votes), key=lambda c: (-votes.count(c), c))


def grade(payload: dict, seed: int = 502) -> dict:
    X, y, X_test = _data(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def matches(k):
        want, got = [_vote(X, y, p, k) for p in X_test], payload.get(f"k{k}")
        right = sum(a == b for a, b in zip(got, want)) if isinstance(got, list) else 0
        return got == want, f"{right}/{len(want)} points correct"

    add("k1", "k=1 uses the nearest point", *matches(1))
    add("k3", "k=3 majority vote", *matches(3))
    add("k15", "k=15 majority vote", *matches(15))
    add("k4", "k=4, where votes are often tied", *matches(4))
    add("tie", "A tied vote goes to the smallest class", payload.get("tie") == [1], f"got {payload.get('tie')}")
    add("train", "k=1 returns each training point's own class", payload.get("train") == y.tolist(), "120 training points")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
