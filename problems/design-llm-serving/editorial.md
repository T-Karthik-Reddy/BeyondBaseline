# Editorial: Serving an LLM Chat Product on GPUs

## Core Intuition
Sizing an LLM inference cluster always comes down to a race between two independent hardware limits: **GPU memory capacity** (dominated by KV-cache for concurrent requests) and **GPU compute/bandwidth throughput** (tokens generated per second). You must compute both ceilings separately and provision for whichever requires more GPUs. Assumptions about "LLMs are always memory-bound" fail whenever prompt lengths are modest and latency keeps concurrency moderate.

## Exact Capacity Walkthrough
Using decimal units (`1 GB = 10^9 bytes`) from `grader/spec.json`:
1. **Peak Request Rate:** `(2,592,000 / 86,400) × 4 = 30 × 4 = 120 requests/s`.
2. **KV-Cache per Request:** `2 × 32 × 8 × 128 × 2 = 131,072 bytes/token` (`FP16`/`BF16`). Across `2,000` reserved tokens (`1,500` in + `500` out): `0.262 GB/request`.
3. **Requests per GPU:** Usable VRAM is `80 × 0.9 = 72 GB`. Minus `16 GB` weights (`8B × 2 bytes`) and `4 GB` workspace leaves `52 GB` for KV-cache: `floor(52 / 0.262) = 198 requests/GPU`.
4. **Active Requests (Little's Law):** `L = λ × W = 120 × 13 s = 1,560`.
5. **GPUs Needed:** Memory needs `ceil(1,560 / 198) = 8`. Speed needs `ceil(120 × 500 / 5,000) = 12`. Max wins: **`12 GPUs`** (**throughput-bound**).
6. **Daily Cost:** `12 × 24 × 2.50 = USD 720/day`.

## Tradeoff: Long Shared-Prefix Freezes
When every prompt starts with the same 6,000-token handbook, replies freeze during prefill due to **head-of-line blocking**, not total FLOPs or VRAM.
- **Static batching** forces short requests to wait for the longest sequence.
- **2× memory GPUs** fix a bottleneck you do not have.
- **Truncating to 1,500 tokens** drops the user's question.
- **`prefix-cache-chunked`** caches the 6,000-token KV blocks once per GPU and interleaves remaining prompt chunks with decode steps so active streams never stall.

## Edge Cases & Failure Modes
- **GQA vs. MHA:** With 32 KV heads instead of 8, KV-cache jumps `4×` to `1.049 GB/request` (`49 requests/GPU`), flipping the cluster memory-bound at `32 GPUs`.
- **OOM preemptions:** Oversubscribing KV-cache during long-prompt bursts causes evictions without PagedAttention or admission control.
- **Redundancy:** Real fleets add `N+1`/`N+2` spares for deploys/failures and autoscale down at night.

## Production Lessons
Always compute both memory and throughput ceilings before buying GPUs. Pair continuous batching with prefix caching and chunked prefill to protect time-between-tokens as prompts grow.
