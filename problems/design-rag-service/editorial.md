# Editorial: Back-of-the-Envelope RAG Sizing

- **Raw vectors (`float32`):** `5,000,000 × 768 × 4 bytes = 15.36 GB` (`14.31 GiB`).
- **With HNSW 1.5× overhead:** `15.36 × 1.5 ≈ 23.04 GB`.
- **Average → Peak QPS:** `20M / 86,400 = 231.48 QPS` → `×3 = 694.4 QPS`.
- **Post-cache vector QPS:** `694.4 × 0.65 ≈ 451.4 QPS`.
- **Retrieval latency budget:** `180 - (12 + 28 + 65 + 30) = 45 ms`.
- **Monthly RAM cost:** `23.04 GB × 730 h × $0.008 ≈ $135 / month`.

> **Key engineering insight:** With a 45 ms retrieval budget and `~23 GB` HNSW index, the entire index fits comfortably inside a single `32 GB` node — or `~6 GB` with `int8` scalar quantization + rescoring! You do **not** need a complex distributed shard cluster on day one.
