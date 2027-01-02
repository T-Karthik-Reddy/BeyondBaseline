# Editorial: Reciprocal Rank Fusion (RRF)

## Core Intuition & Math

Hybrid search combines heterogeneous retrievers—BM25 lexical, dense vector, and sparse learned indexes—whose raw scores live on incompatible, uncalibrated scales. Merging raw scores breaks whenever query difficulty shifts a retriever's distribution.

Reciprocal Rank Fusion (RRF) ignores raw scores and fuses **rank positions** only:

`score(d) = Σ_{r ∈ rankings} 1 / (k + rank(d, r))`

Here `rank(d, r)` is 1-indexed, and missing documents contribute `0`. The constant `k` (classically `60`, Cormack et al., 2009) prevents rank `1` from overwhelming ranks `2–5`. With `k = 60`, rank `1` contributes `1/61 ≈ 0.01639` and rank `2` gives `1/62 ≈ 0.01613`, favoring multi-retriever consensus over a single outlier hit.

## Algorithm Walkthrough

1. **Initialize map:** Create `scores: dict[str, float] = {}`.
2. **Accumulate reciprocal ranks:** For each `ranking` in `rankings`, iterate `enumerate(ranking, start=1)` and update `scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)`.
3. **Deterministic sort:** Sort `scores.items()` by `(-kv[1], kv[0])`—descending fused score, breaking ties alphabetically by doc ID—and return the ordered document IDs.

## Complexity

Let `M = Σ |ranking|` be total entries across all lists and `U ≤ M` be unique document IDs.

- **Time:** `O(M + U log U)`—one hash-map pass plus sorting unique IDs.
- **Space:** `O(U)` for `scores` and the returned list.

## Edge Cases & Numerical Pitfalls

- **Empty inputs:** `[]` or `[[], []]` cleanly returns `[]`.
- **Disjoint lists:** Each document keeps its single `1 / (k + rank)` contribution; equal ranks tie-break alphabetically.
- **Duplicate IDs in one list:** The reference loop sums every occurrence. Deduplicate each retriever's output upstream so a buggy source cannot double-count a document.
- **Floating-point rounding:** Adding the same ranks in different orders can differ by `1 ULP` (`~1e-17`), occasionally disturbing exact tie-breaks.
- **Negative `k`:** If `k + rank == 0`, division by zero occurs. Keep `k ≥ 0`.

## Production Lessons

RRF is the default hybrid fusion strategy in Elasticsearch, OpenSearch, and Qdrant because it requires zero training data and stays robust across domains. Lower `k` boosts top-1 precision; higher `k` favors cross-retriever agreement. Once click logs or relevance labels exist, weighted RRF or a cross-encoder reranker over the top-`N` fused hits usually delivers the next lift.
