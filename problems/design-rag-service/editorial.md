# Editorial: Constrained RAG Service Capacity Design

Capacity sizing starts by turning product SLAs into hard memory, throughput, and latency ceilings. Before proposing distributed vector clusters, check whether a single well-provisioned node can already satisfy the workload with room to spare.

## Exact Capacity Walkthrough

- **Raw vector storage:** `5,000,000 × 768 × 4 bytes = 15,360,000,000 bytes`, which is `15.36 GB` in decimal units (`14.31 GiB` in binary `1024³` units).
- **HNSW index RAM:** Multiplying by the `1.5×` graph-link and alignment overhead gives `15.36 × 1.5 = 23.04 GB`. Even with OS page cache and runtime headroom, this fits inside a single `32 GB` memory-optimized instance.
- **Peak burst QPS:** `20,000,000 / 86,400 = 231.48` average QPS. Applying the `3×` peak-hour burst factor yields `694.44 QPS`.
- **Uncached backend QPS:** A `35%` exact or semantic cache hit rate absorbs `243.06 QPS`, leaving `694.44 × 0.65 = 451.39 QPS` hitting the retrieval tier.
- **Retrieval latency budget:** Subtracting fixed stages from the `180 ms` p99 ceiling leaves `180 − (12 + 28 + 65 + 30) = 45 ms` for combined vector and BM25 search, fusion, and fan-out.
- **Monthly RAM cost:** `23.04 GB × 730 hours × USD 0.008 / GB-hour = USD 134.55` per month (about `USD 135`). Memory is rarely the dominant RAG bill; reranker GPUs and LLM tokens usually dwarf it.

## Tradeoffs and the 8 GB Constraint

When memory drops from `32 GB` to `8 GB`, brute-force scans from cold object storage blow past `45 ms` immediately, and dropping 75% of embedding dimensions without retraining destroys semantic recall. Scalar `int8` quantization is the right lever: compressing each `float32` coordinate from 4 bytes to 1 byte cuts raw vectors to `3.84 GB` and leaves roughly `5.8–8 GB` once graph links are included. Because quantization introduces small distance errors, fetch a wider candidate set (`top-100`) and rescore using `float32` vectors on SSD or the downstream cross-encoder reranker to keep `top-20` recall at or above `97%`.

## Edge Cases and Failure Modes

Multi-tenant RAG breaks in subtle ways that pure QPS averages hide:
- **Filter selectivity collapse:** Heavy tenant or ACL filters can force HNSW to traverse dead neighbors and spike p99 latency past `45 ms`.
- **Cache stampedes and cold starts:** A sudden drop in cache hit rate multiplies backend QPS from `451` toward `694`.
- **Index bloat from deletes:** Frequent document updates leave tombstones in HNSW graphs, requiring periodic compaction or background rebuilds.

## Production Lessons

Keep the serving topology as simple as the math allows. Add replication for high availability and tail-latency isolation rather than sharding for capacity that fits in one machine. Instrument per-stage latency histograms, cache hit ratio, and recall against an exact baseline so quantization or filter regressions surface before users notice.
