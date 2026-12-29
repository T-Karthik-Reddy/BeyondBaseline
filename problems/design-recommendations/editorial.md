# Editorial: Two-Tower Recommendation Capacity Sizing

- **Peak User QPS:** `43,200,000 / 86,400 = 500 avg QPS` → `500 × 3 = 1,500 QPS`.
- **QPS Saved by Cache (30%):** `1,500 × 0.30 = 450 QPS` (leaving `1,050` uncached backend QPS).
- **Quantized Item Index RAM:** `25,000,000 × 128 × 1 byte × 1.25 = 4.00 GB` (`3.73 GiB`).
- **Candidate Retrieval Bandwidth:** `1,050 QPS × 500 candidates × 32 bytes × 8 bits = 134.4 Mbps`.
- **Deep Ranking Latency Budget:** `80 - (6 + 16 + 18 + 10) = 30 ms`.
- **Monthly Serving Fleet Cost:** `(1,050 / 150) × $240 = 7 × $240 = $1,680 / month`.

> **Key engineering insight:** Quantizing item vectors to `int8` shrinks a `25M`-item index from `~16 GB` down to `4 GB`, letting every replica hold the full ANN index in RAM and leaving a healthy `30 ms` budget for the cross-feature deep ranker. For cold-start freshness within `60 s`, append new item embeddings into a small streaming delta index alongside a metadata/popularity candidate lane rather than blocking on full index rebuilds.
