import math

import numpy as np


def _lists(seed):
    rng = np.random.default_rng(seed)
    return [[int(v) for v in rng.integers(0, 5, size=n)] for n in (6, 9, 12, 20)]


def _ndcg(rels, k):
    def dcg(values):
        return sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(values[:k]))

    return dcg(rels) / dcg(sorted(rels, reverse=True))


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 602) -> dict:
    lists = _lists(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("at3", "NDCG@3 on random rankings", _close(payload.get("at3"), [_ndcg(r, 3) for r in lists]), f"got {payload.get('at3')}")
    add("full", "NDCG over the whole list", _close(payload.get("full"), [_ndcg(r, len(r)) for r in lists]), f"got {payload.get('full')}")
    add("beyond", "k larger than the list", _close(payload.get("beyond"), [_ndcg(r, 50) for r in lists]), "k=50")
    add("perfect", "The best order scores 1", _close(payload.get("perfect"), 1.0), f"got {payload.get('perfect')}")
    add("missed", "Relevant items below rank k still count in the ideal", _close(payload.get("missed"), 0.0), f"got {payload.get('missed')}")
    add("zero", "No relevant items, or no items, scores 0", _close(payload.get("zero"), [0.0, 0.0]), f"got {payload.get('zero')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
