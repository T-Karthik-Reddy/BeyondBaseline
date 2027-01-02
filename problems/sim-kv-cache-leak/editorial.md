# Editorial: The KV Cache That Ate the Context

KV-cache bugs are notorious because a single short prompt almost never triggers them. When sequence length stays below `max_len`, positional tests only inspect output shapes, and only one request runs per process, all three defects stay invisible.

## Root Causes

**1. Unbounded cache growth (`cache.py`).**
`KVCache.append()` concatenated every new key/value block onto `self.k` and `self.v` without enforcing `self.max_len`. Because attention cost scales linearly with cached sequence length per decode step (and total prefill+decode memory scales with `O(T * d)`), an unbounded cache turns long conversations into GPU out-of-memory crashes and steadily degrades time-per-output-token (TPOT). Slicing to `[-self.max_len:]` keeps the most recent window bounded while `total_seen` preserves the true sequence length offset.

**2. Missing positional offset (`attention.py`).**
`apply_position_offset()` computed positions with `np.arange(0, seq_len)` instead of `np.arange(start_pos, start_pos + seq_len)`. During prefill this happened to be correct because `start_pos == 0`. During autoregressive decode (`seq_len == 1`), every newly generated token received position `0`, colliding with the very first prompt token in key/query dot-product space. The model still returned finite logits, so shape checks passed—yet attention patterns diverged completely from full-sequence prefill.

**3. Missing per-request reset (`decoder.py`).**
`RequestDecoder.decode()` reused `self.cache` across calls without invoking `self.cache.clear()`. Every subsequent request attended directly to keys and values left behind by previous requests. Beyond producing corrupted outputs, in a multi-tenant serving stack this is a severe privacy and security incident: prompt tokens from user A influence—and can be leaked by—responses generated for user B.

## Production Failure Signature

In live LLM serving, these bugs present as:
- Monotonically rising VRAM usage and steadily climbing p99 decode latency (unbounded cache).
- Garbage or repetitive output starting right after the first generated token, even though prompt perplexity looks normal (zeroed position offset).
- Non-reproducible outputs that depend on traffic history and cross-tenant prompt leakage (dirty cache reuse).

## Complexity and Performance

Bounding the cache caps attention score memory at `O(max_len * d)` per head and keeps per-token decode cost at `O(max_len * d)` instead of `O(T * d)`. In production engines such as vLLM or TensorRT-LLM, a ring buffer or paged block allocator replaces `np.concatenate` to avoid `O(max_len)` copies on each append. Applying `start_pos` adds zero asymptotic overhead (`O(seq_len * d)`), and clearing the cache between requests is `O(1)`.

## Prevention

1. Always include a parity test asserting that incremental cached decoding produces the exact same logits (within floating-point tolerance) as full-sequence prefill.
2. Stress-test cache capacity with inputs exceeding `max_len` by at least 2x, verifying both length bounds and eviction policy.
3. Run back-to-back requests on the same decoder instance and assert bitwise identity with a freshly constructed instance (and zero retained cache entries).
