import math

import numpy as np


def _docs(seed):
    rng = np.random.default_rng(seed)
    words = ["model", "data", "loss", "train", "batch", "token", "layer", "graph", "query"]
    weights = np.array([9, 7, 5, 4, 3, 2, 2, 1, 1]) / 34
    return [[words[i] for i in rng.choice(9, size=n, p=weights)] for n in (4, 9, 15, 6, 11, 3)]


def _tfidf(docs):
    vocab = sorted({t for d in docs for t in d})
    rows = []
    for doc in docs:
        row = [doc.count(t) * (math.log((1 + len(docs)) / (1 + sum(t in d for d in docs))) + 1) for t in vocab]
        length = math.sqrt(sum(v * v for v in row))
        rows.append([v / length if length else 0.0 for v in row])
    return rows, vocab


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 605) -> dict:
    cases = {
        "small": [["cat", "sat"], ["cat", "dog"], ["dog", "ran", "ran"]],
        "random": _docs(seed),
        "empty_doc": [["b", "a", "b"], [], ["a"]],
    }
    want = {name: _tfidf(docs) for name, docs in cases.items()}
    got = {name: payload.get(name) or {} for name in cases}
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("vocab", "Vocabulary is sorted and has no repeats", all(got[c].get("vocab") == want[c][1] for c in cases), f"got {got['small'].get('vocab')}")
    add("small", "Three short documents", _close(got["small"].get("matrix"), want["small"][0]), f"got {got['small'].get('matrix')}")
    add("random", "Six documents with repeated words", _close(got["random"].get("matrix"), want["random"][0]), f"{len(want['random'][1])} terms")
    add("empty", "An empty document is a row of zeros", _close(got["empty_doc"].get("matrix"), want["empty_doc"][0]), f"got {got['empty_doc'].get('matrix')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
