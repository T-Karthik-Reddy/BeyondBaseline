# Ranking Metrics (DCG@K & NDCG@K)

Implement `ndcg_at_k(relevances, k)` using:
- `DCG@K = sum_{i=0}^{k-1} (2^rel_i - 1) / log2(i + 2)`
- `NDCG@K = DCG@K / IDCG@K` (return `0.0` if `IDCG@K == 0`).

`IDCG@K` is the DCG@K of the **whole** list sorted from most to least relevant. `k` can be larger than the list.
