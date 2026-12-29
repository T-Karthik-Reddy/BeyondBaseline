## Hint 1 — Traffic & Cache Math
`43,200,000 / 86,400 = 500` average QPS. Multiply by the `3×` burst factor for `user_qps`, then take `30%` of that for `cache_saved_qps`. The remaining `70%` hits the ANN + Ranking backend (`uncached_qps`).

## Hint 2 — Index RAM & Candidate Bandwidth
For `int8` embeddings, each vector takes `128 × 1` byte before the `1.25×` ANN overhead. For network bandwidth in **Mbps**, remember to multiply bytes by `8` bits/byte (`uncached_qps × 500 × 32 × 8 / 1e6`).

## Hint 3 — Cold-Start & Freshness Trade-Off
Rebuilding a `25M`-item graph takes tens of minutes, failing the `60 s` freshness requirement. A streaming item encoder + appendable delta index + content/popularity cold-start lane keeps latency bounded at `<= 80 ms` p99.
