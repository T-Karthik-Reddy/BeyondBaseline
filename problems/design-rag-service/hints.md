## Hint 1 — Conceptual
Raw vector bytes = `N_chunks * dim * bytes_per_float`. Convert bytes to GiB (`1024^3`) or decimal GB (`10^9`) — both are accepted within tolerance!

## Hint 2 — Diagnostic
Average QPS = `20,000,000 / 86,400 ≈ 231.5 QPS`. Peak QPS = `avg * 3`. Effective backend QPS after a 35% cache hit rate = `peak * (1 - 0.35)`.

## Hint 3 — Implementation
If total RAM budget is too tight for `float32` HNSW in memory, scalar `int8` quantization cuts vector storage by `4×` with minimal recall loss when paired with a reranker.
