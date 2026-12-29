# Real-Time Two-Tower Recommendation Stack

You are sizing a two-stage **Retrieval + Deep Ranking Recommendation Service** for a high-throughput feed under strict p99 latency and freshness SLAs.

## Workload & Infrastructure Assumptions

- **Daily traffic:** `43,200,000` recommendation requests/day (`86,400` seconds/day) with a `3×` peak-hour burst factor.
- **Feed cache:** `30%` of peak user requests hit a short-TTL precomputed feed cache and skip backend retrieval/ranking.
- **Item catalog:** `25,000,000` active items.
- **Item tower index:** Each item is stored as a `128`-dimensional `int8` quantized embedding (`1 byte` per dimension) with `1.25×` ANN graph/metadata overhead.
- **Candidate fan-out:** Every uncached request fetches `500` candidate items (`32 bytes` per item ID + features/score payload) from the ANN tier to the Ranking tier.
- **End-to-end p99 latency budget:** `80 ms` total:
  - API gateway + auth: `6 ms`
  - User tower inference + online feature fetch: `16 ms`
  - ANN candidate retrieval (`top-500`): `18 ms`
  - Network + response serialization margin: `10 ms`
  - **Question:** What is the maximum remaining latency budget for **deep ranking & re-ranking**?
- **Serving fleet cost:** Each stateless serving replica handles `150` uncached QPS and costs `$240 / month`.

Fill in all six quantitative capacity fields and select the best architecture trade-off for real-time item cold-start and index freshness.
