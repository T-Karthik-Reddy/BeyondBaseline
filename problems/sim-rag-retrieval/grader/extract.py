import json
import numpy as np

from chunker import chunk_document
from retriever import Retriever
from cache import QueryCache


def run_extract(seed: int = 909):
    rng = np.random.default_rng(seed)

    docs = [
        {"text": "Multi-tenant RBAC enforces workspace isolation across all shards. Tokens rotate hourly.", "metadata": {"doc_id": "sec-1", "section": "security", "version": 4}},
        {"text": "Deprecated billing export guide from v1. Do not use legacy CSV endpoints.", "metadata": {"doc_id": "bil-0", "section": "billing", "version": 1}},
        {"text": "Retries use exponential backoff with jitter capped at 30 seconds for API gateways.", "metadata": {"doc_id": "ops-2", "section": "reliability", "version": 2}},
    ]
    all_chunks = []
    for d in docs:
        all_chunks.extend(chunk_document(d, chunk_size=50, overlap=10))

    # Build synthetic vectors where an unnormalized distractor dominates raw dot product
    n_chunks = len(all_chunks)
    vecs = np.zeros((n_chunks, 4), dtype=np.float64)
    sec_idx = None
    for i, ch in enumerate(all_chunks):
        if i == 0:
            vecs[i] = [1.0, 0.1, 0.0, 0.0]  # true aligned security match (unit-ish)
            sec_idx = i
        elif i == 1:
            vecs[i] = [12.0, 120.0, 0.0, 0.0]  # huge norm distractor (orthogonal-ish!)
        else:
            vecs[i] = rng.normal(0.0, 0.3, size=(4,))
            vecs[i, 2] += 1.0

    ret = Retriever(all_chunks, vecs)
    unfiltered = ret.search(np.array([3.0, 0.2, 0.0, 0.0]), top_k=2, section=None)
    filtered = ret.search(np.array([0.0, 0.0, 1.0, 0.0]), top_k=2, section="reliability")

    # Zero vector guard check
    ret_zero = Retriever([{"text": "z", "metadata": {"section": "z"}}], np.zeros((1, 4)))
    zero_res = ret_zero.search(np.zeros(4), top_k=1)

    # Cache burst test (Mid-Session Constraint Shift: 250 unique queries, max_size=32)
    cache = QueryCache(max_size=32)
    for i in range(250):
        cache.put(f"query_{i}", f"result_{i}")
    hot_hit = cache.get("query_249")
    old_evicted = cache.get("query_0") is None

    return {
        "chunks_meta": [c.get("metadata", {}) for c in all_chunks],
        "top_unfiltered": unfiltered[0] if unfiltered else None,
        "filtered_sections": [r.get("metadata", {}).get("section") for r in filtered],
        "zero_score_finite": bool(np.isfinite(zero_res[0]["score"])) if zero_res else False,
        "cache_len_after_burst": int(len(cache)),
        "hot_hit_ok": hot_hit == "result_249",
        "old_evicted": bool(old_evicted),
        "expected_sec_idx": sec_idx,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
