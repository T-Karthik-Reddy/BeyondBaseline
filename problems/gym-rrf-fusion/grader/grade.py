from fractions import Fraction

import numpy as np


def _rankings(seed):
    rng = np.random.default_rng(seed)
    docs = [f"doc{i}" for i in range(30)]
    return [[docs[i] for i in rng.permutation(30)[:n]] for n in (18, 12, 7)]


def _fuse(lists, k):
    """Exact fractions, so equal scores are really equal."""
    docs = {d for ranking in lists for d in ranking}
    score = {d: sum(Fraction(1, k + r.index(d) + 1) for r in lists if d in r) for d in docs}
    return sorted(docs, key=lambda d: (-score[d], d))


def grade(payload: dict, seed: int = 603) -> dict:
    lists = _rankings(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def matches(case, want):
        got = payload.get(case)
        return got == want, f"got {str(got)[:90]}"

    add("k10", "Three lists of different lengths, k=10", *matches("k10", _fuse(lists, 10)))
    add("k1", "k=1, where the top ranks matter most", *matches("k1", _fuse(lists, 1)))
    add("default", "k is 60 by default", *matches("default", _fuse(lists, 60)))
    add("single", "One list keeps its order", *matches("single", ["zebra", "apple", "mango"]))
    add("ties", "Equal scores are sorted by document ID", *matches("ties", _fuse([["b", "c", "a"], ["a", "c", "b"], ["e"], ["d"]], 2)))
    add("empty", "Empty lists are ignored", *matches("empty", ["x", "w"]))

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
