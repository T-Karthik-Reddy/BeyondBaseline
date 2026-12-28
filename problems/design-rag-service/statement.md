# Constrained RAG Service Capacity Design

You are designing a multi-tenant documentation **RAG Retrieval Service** with the following SLA and workload assumptions:

- **Corpus:** `5,000,000` text chunks.
- **Embedding dimension:** `768` (`float32`, 4 bytes/element).
- **HNSW graph overhead:** `1.5×` raw vector size (for index links & alignment).
- **Peak traffic:** `20,000,000` queries per day, with a `3×` peak-hour burst factor above average QPS.
- **End-to-end p99 latency budget:** `180 ms` total:
  - API gateway + auth: `12 ms`
  - Query embedding: `28 ms`
  - Reranker (top-20): `65 ms`
  - LLM streaming TTFT margin reserved: `30 ms`
  - **Question:** What is the max remaining latency budget for **vector + BM25 retrieval**?
- **Query cache:** `35%` exact/semantic cache hit rate cuts vector-store peak QPS.
- **Monthly cloud memory budget:** At `$0.008 / GB-hour` (730 hrs/month), approximate monthly RAM cost for HNSW-indexed vectors (rounded to nearest dollar).

Complete every quantitative field in the worksheet to verify your capacity math, then pick the best architecture trade-off!
