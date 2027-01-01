# Cosine Top-K Retrieval & Recall@K

Implement `retrieve_topk(queries, docs, k)` returning integer indices of shape `(N_q, k)` ordered from highest to lowest cosine similarity.

- Handle zero-norm vectors safely without `NaN` (`eps = 1e-12`).
- Return indices sorted descending by similarity for each query.
