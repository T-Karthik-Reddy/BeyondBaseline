# Editorial: BM25 & Hybrid Search (RRF)

Production RAG pipelines rarely rely on dense embeddings alone. Dense vectors capture paraphrases and intent, while lexical search excels at exact identifiers, error codes, SKUs, and rare acronyms. Combining **Okapi BM25** with **Reciprocal Rank Fusion (RRF)** delivers the strengths of both without fragile score calibration.

## Core Math and Intuition

BM25 improves over naive term frequency (TF-IDF) with two safeguards:
1. **Non-negative smoothed IDF:** `idf(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1.0)`. Adding `1.0` inside the logarithm prevents ubiquitous terms (appearing in more than half the corpus) from producing negative scores.
2. **Term saturation and length normalization:** `tf_sat = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`. Parameter `k1` (default `1.5`) caps how much repeating a single word can boost a document, while `b` (default `0.75`) penalizes verbose documents relative to average length `avgdl`.

**Why RRF beats linear score blending:** Dense cosine similarities are bounded in `[-1, 1]`, whereas BM25 scores are unbounded in `[0, ∞)` and swing wildly with query length. Summing raw scores lets BM25 drown out dense matches on keyword-heavy queries. RRF discards raw magnitudes and sums only reciprocal ranks: `rrf(doc) = Σ 1 / (k + rank_1_indexed(doc, r))`. The smoothing constant `k = 60` prevents a single `#1` rank in one retriever from overwhelmingly dominating solid `#3`–`#5` consensus across both retrievers.

## Exact Solution Walkthrough

In `reference.py`:
- **`bm25_scores`:** Return `[]` immediately when `docs` is empty. Precompute per-document `Counter` maps and global document frequency `df` in one pass over the corpus. For each document, return `0.0` if `dl == 0` or `avgdl == 0` to avoid division by zero. Note that `reference.py` is `O(sum(len(d)) + N * len(query))`, whereas `alternative.py` calls `d.count(q)` inside the loop, repeatedly rescanning each document for every query token.
- **`reciprocal_rank_fusion`:** Iterate over every ranked list with `enumerate(ranking, start=1)` to ensure 1-indexed ranks, accumulate `1.0 / (k + rank_idx)` per `doc_id`, and sort unique IDs by `(-scores[d], d)` for descending score with deterministic ascending-ID tie-breaking.

## Edge Cases and Failure Modes

- **Repeated query terms:** Summing over `for term in query` naturally weights repeated query tokens, matching the exact formula in the specification.
- **Empty documents or corpus:** Guard `n == 0` and `dl == 0 or avgdl == 0` so empty docs return `0.0` safely.
- **Disjoint rankings:** RRF handles partial overlap gracefully—a document appearing in only one retriever still receives its single-list reciprocal score.
- **Duplicate IDs inside one ranking:** Upstream retrievers should deduplicate before fusion; otherwise a repeated doc ID receives two rank contributions.

## Production Lessons

In live serving, use inverted posting lists instead of scanning every document, and fetch a generous window (e.g., `top-100` each from BM25 and HNSW) before fusing with RRF. Tune `k1`, `b`, and `k` only against labeled `recall@20`.
