# Editorial: Visual Search over 500 Million Images

At half a billion images, exact vector search in RAM is financially impractical. Combining **IVF clustering** with **compressed in-memory codes** and **SSD-backed full-vector reranking** achieves both low latency and high recall on a modest hardware footprint.

## Exact Capacity Walkthrough

Using decimal units (`1 GB = 10⁹ bytes`, `1 MB = 10⁶ bytes`):
- **Full vectors on SSD:** `500,000,000 × 512 × 4 = 1,024 GB` (`1.024 TB`). Keeping these in DRAM would require a fleet of high-memory servers just for raw embeddings.
- **Compressed codes in memory:** Storing a `64`-byte product-quantized code plus an `8`-byte ID per image takes `500,000,000 × 72 = 36 GB`. That fits comfortably inside a single machine's RAM.
- **Codes scanned per query:** Probing `64` out of `65,536` balanced clusters touches `500,000,000 × 64 / 65,536 = 488,281` codes per query—roughly `0.1%` of the catalog.
- **Cluster-scan latency budget:** Out of `150 ms` at p99, non-scan stages take `10 + 30 + 25 + 15 = 80 ms`, leaving `70 ms` for inverted-list scanning and top-200 selection.
- **Peak SSD read throughput:** Reranking `200` candidates at `1,000 QPS` reads `2,048 bytes` (`512 × 4`) per vector: `1,000 × 200 × 2,048 / 1e6 = 409.6 MB/s`. Modern NVMe SSDs handle sequential bandwidth far above this, though random IOPS for `200,000` small reads per second requires careful layout, batching, and OS page-cache tuning.
- **Backfill GPUs:** Embedding `500,000,000` images in `5` days (`432,000` seconds) requires `1,157.4` images/sec. At `400` images/sec per GPU, `1,157.4 / 400 = 2.89`, so rounding up gives **3 GPUs** minimum (provision 4 in practice for retries and image-decoding bottlenecks).

## Zero-Downtime Model Migration

Two distinct embedding models learn incompatible vector spaces, even when both output `512` dimensions. Comparing a new query vector against old image vectors produces silent, garbage rankings with zero runtime errors. Always build a complete **parallel index** with the new model:
1. Dual-write every newly uploaded product image to both the old and new pipelines during the backfill.
2. Validate recall and relevance offline and via shadow traffic on real queries.
3. Atomically switch query routing to the new index, keeping the old index warm briefly for instant rollback.

## Edge Cases and Production Lessons

Cluster imbalance is the classic IVF tail-latency killer: if popular categories (such as black shoes) produce oversized posting lists, p99 scan time spikes far above the average `488,281` codes. Monitor `recall@200` versus exact search, per-cluster size skew, and NVMe random-read queue depth. Remember that changing `nprobe` (the `64` clusters scanned) gives you a live runtime knob to trade latency for recall during traffic spikes.
