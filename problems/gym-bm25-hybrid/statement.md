# BM25 & Hybrid Search (RRF)

Implement the core lexical and fusion primitives of hybrid RAG retrieval in pure Python + NumPy:

1. `bm25_scores(docs: list[list[str]], query: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]`
   - Computes Okapi BM25 score for each tokenized document against `query`:
     ```text
     idf(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1.0)
     tf_sat = tf * (k1 + 1) /
              (tf + k1 * (1 - b + b * doc_len / avgdl))
     score  = Σ_{t in query} idf(t) * tf_sat(t)
     ```
   - Returns a list of `N` floats (one score per document). Handle empty docs cleanly.
2. `reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]`
   - Given multiple ranked lists of document IDs (best first), score each doc:
     ```text
     rrf(doc) = Σ_{r in rankings}
                  1 / (k + rank_1_indexed(doc, r))
     ```
   - Return all unique document IDs sorted by **descending RRF score** (break ties by **ascending doc ID**).
