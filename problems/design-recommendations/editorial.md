# Editorial: Real-Time Two-Tower Recommendation Stack

Two-tower retrieval decouples catalog scale from ranking complexity. By projecting users and items into a shared embedding space, the system can narrow `25,000,000` items to `500` candidates in milliseconds and spend its compute budget on a high-signal deep ranker.

## Exact Capacity Walkthrough

- **Peak user QPS:** `43,200,000 / 86,400 = 500` average QPS. With the `3×` peak-hour burst factor, peak traffic reaches `1,500 QPS`.
- **Cache savings and backend QPS:** A `30%` feed cache hit rate saves `1,500 × 0.30 = 450 QPS`, leaving `1,050` uncached QPS entering the retrieval and ranking pipeline.
- **Quantized item index RAM:** Each of the `25,000,000` active items uses `128` dimensions at `1 byte` (`int8`) plus `1.25×` ANN overhead: `25,000,000 × 128 × 1 × 1.25 = 4,000,000,000 bytes = 4.00 GB` (`3.73 GiB`). Compared with `~16 GB` in `float32`, quantization lets every serving replica keep the entire index resident in local RAM with zero cross-shard network hops.
- **Candidate network bandwidth:** Each uncached request ships `500 × 32 = 16,000 bytes` (`128,000 bits`) to the ranker. At `1,050 QPS`, aggregate bandwidth is `1,050 × 500 × 32 × 8 / 1e6 = 134.4 Mbps`, comfortable for standard intra-AZ links.
- **Deep ranking latency budget:** From the `80 ms` p99 SLA, fixed stages consume `6 + 16 + 18 + 10 = 50 ms`, leaving `30 ms` for deep ranking and re-ranking (including diversity rules or business constraints).
- **Monthly serving fleet cost:** At `150` uncached QPS per replica, you need `1,050 / 150 = 7` replicas. At `USD 240` each, baseline fleet cost is `7 × USD 240 = USD 1,680` per month (before adding N+1 failover headroom).

## Cold-Start and 60-Second Freshness Tradeoff

When `50,000` new items arrive per hour (`~13.9 items/sec`) and must be discoverable within `60 seconds`, rebuilding a `25M`-item HNSW/IVF graph is operationally prohibitive, and synchronous retraining inside the `80 ms` request path would violate the SLA instantly. The practical architecture pairs two mechanisms:
1. **Streaming delta ANN index:** Compute item-tower embeddings asynchronously as items publish and upsert them into a small, appendable in-memory delta index queried alongside the main static index. Merge the delta into the base index periodically offline.
2. **Cold-start fallback lane:** New items lack historical engagement signals, so blend a lightweight content- or popularity-based candidate lane into the `500`-item pool before deep ranking.

## Edge Cases and Production Lessons

Watch for quantization recall drift on niche segments, popularity feedback loops when fallback lanes over-allocate impressions, and cache staleness for users whose session intent shifts mid-visit. In production, `int8` co-located indexes dramatically reduce tail latency compared to distributed vector lookups, and separating the delta write path from the immutable base index eliminates lock contention during peak traffic.
