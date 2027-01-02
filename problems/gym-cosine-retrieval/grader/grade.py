import math

import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    docs = rng.normal(size=(40, 8)) * rng.uniform(0.05, 20.0, size=(40, 1))
    queries = rng.normal(size=(12, 8)) * rng.uniform(0.05, 20.0, size=(12, 1))
    docs[5] = 0.0
    return docs, queries


def _cosine(a, b):
    length = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / length if length > 0 else 0.0


def grade(payload: dict, seed: int = 504) -> dict:
    docs, queries = _data(seed)
    order = [sorted(range(len(docs)), key=lambda j: -_cosine(q, docs[j])) for q in queries]
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def matches(key, k):
        got = payload.get(key)
        if not isinstance(got, list) or len(got) != len(order):
            return False, "expected one row of indices per query"
        right = sum(g == o[:k] for g, o in zip(got, order))
        return right == len(order), f"{right}/{len(order)} queries correct"

    add("top1", "Nearest document by cosine similarity", *matches("top1", 1))
    add("top5", "Top 5 in order", *matches("top5", 5))
    add("zero-doc", "A document of all zeros has similarity 0", *matches("all", 40))
    zero = payload.get("zero_query") or []
    fine = len(zero) == 2 and all(isinstance(r, list) and len(set(r)) == 5 and all(0 <= j < 40 for j in r) for r in zero)
    add("zero-query", "A query of all zeros does not break the others", fine and zero[1] == order[0][:5], f"got {zero}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
