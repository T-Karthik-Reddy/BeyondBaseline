# Editorial: Serving an LLM Chat Product on GPUs

- **Peak requests:** `2,592,000 / 86,400 × 4 = 30 × 4 = 120` per second.
- **KV-cache per request:** `2 × 32 × 8 × 128 × 2 = 131,072` bytes per token, and `× 2,000 = 0.262 GB`.
- **Requests that fit on one GPU:** `80 × 0.9 − 16 − 4 = 52 GB` for the cache, and `52 / 0.262 = 198`.
- **Active requests at the peak:** `120 × 13 = 1,560`.
- **GPUs:** memory needs `1,560 / 198 = 7.9`, so 8. Speed needs `120 × 500 / 5,000 = 12`. The larger number wins: **12**.
- **Cost:** `12 × 24 × $2.50 = $720` per day.

> **Key insight:** the KV-cache is what limits how many users share a GPU, but it is not always the bottleneck. Here speed is. Buying GPUs with more memory would not help. A faster setup would, for example quantized weights or speculative decoding.

## Keeping replies smooth
With continuous batching, new requests join the batch at every step. Reading a long prompt takes much longer than generating one token, so one long prompt can freeze the replies of everyone else on that GPU. **Chunked prefill** splits the reading into small pieces between generation steps. **Prefix caching** stores the part that all prompts share, so it is only read once.

## What changes the answer
- Fewer key/value heads (grouped-query attention) shrink the cache. With 32 heads instead of 8, only 49 requests would fit, and memory would need 32 GPUs.
- Real traffic needs spare machines for failures and deployments. Scaling down at night lowers the cost.
