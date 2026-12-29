## Hint 1 — Conceptual
Notice the `+ 1.0` inside the BM25 IDF logarithm (`log((N - df + 0.5)/(df + 0.5) + 1.0)`) — this Lucene-style smoothing keeps IDF strictly non-negative even for terms appearing in more than half the corpus.

## Hint 2 — Diagnostic
Ranks in RRF are **1-indexed** (`1 / (k + rank)` where the top item has `rank = 1`, NOT `0`).

## Hint 3 — Implementation
Accumulate `scores[doc_id] += 1.0 / (k + idx + 1)` across every ranking, then sort with `key=lambda doc_id: (-scores[doc_id], doc_id)`.
