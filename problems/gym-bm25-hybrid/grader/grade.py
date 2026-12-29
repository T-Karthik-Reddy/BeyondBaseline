import math
from collections import Counter
import numpy as np


def _ref_bm25(docs, query, k1=1.5, b=0.75):
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    tfs = [Counter(d) for d in docs]
    df = Counter(t for tf in tfs for t in tf)
    out = []
    for d, tf in zip(docs, tfs):
        if not d:
            out.append(0.0)
            continue
        s = 0.0
        for q in query:
            f = tf.get(q, 0)
            if f:
                idf = math.log((n - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * len(d) / avgdl))
        out.append(s)
    return out


def grade(payload: dict, seed: int = 505) -> dict:
    docs = [
        ["bm25", "lexical", "search", "ranking"],
        ["dense", "embedding", "vector", "search"],
        ["bm25", "bm25", "hybrid", "search", "fusion"],
        [],
        ["unrelated", "garden", "flowers"],
    ]
    exp_bm = np.asarray(_ref_bm25(docs, ["bm25", "hybrid"]), dtype=np.float64)
    got_bm = np.asarray(payload["bm25"], dtype=np.float64)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    bm_ok = got_bm.shape == exp_bm.shape and np.allclose(got_bm, exp_bm, atol=1e-7)
    add("bm25-exact", "Okapi BM25 scores match reference", bm_ok, f"max err {float(np.max(np.abs(got_bm - exp_bm))):.2e}" if got_bm.shape == exp_bm.shape else "shape mismatch")

    rank_ok = got_bm.shape == (5,) and got_bm[2] > got_bm[0] > got_bm[1] and got_bm[3] == 0.0
    add("bm25-rank", "Ranks doc 2 > doc 0 > doc 1 & handles empty doc", rank_ok, f"scores={np.round(got_bm, 3).tolist()}")

    rrf_ok = payload["fused"] == [2, 1, 0, 3]
    add("rrf", "RRF fusion produces exact ranking", rrf_ok, f"got {payload['fused']}")

    tie_ok = payload["tie_fused"] == [5, 10]
    add("rrf-tie", "RRF breaks ties by ascending doc ID", tie_ok, f"got {payload['tie_fused']}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
