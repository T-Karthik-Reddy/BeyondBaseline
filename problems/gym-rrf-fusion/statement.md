# Reciprocal Rank Fusion (RRF)

Implement `rrf_fuse(rankings, k=60)` returning document IDs sorted by descending fused score (tie-break alphabetically by doc ID):

`score(d) = sum_{list in rankings} 1 / (k + rank_1_indexed(d, list))`
