# Editorial: Why RRF Beats Naive Score Blending

Dense cosine similarities live in `[-1, 1]`, while BM25 lexical scores are unbounded (`[0, ∞)`). Adding raw scores lets BM25 dominate long keyword-heavy queries. **Reciprocal Rank Fusion (RRF)** uses only ordinal rank positions (`1 / (k + r)`), making it scale-invariant and resilient to outlier scores.
