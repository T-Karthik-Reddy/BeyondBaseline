# Editorial: Scrambled Batches

Dynamic batching trades small amounts of queueing latency for dramatically higher GPU utilization. All three bugs in this serving layer remain completely invisible when tests send uniform-length requests in exact multiples of `max_batch_size`—and cause catastrophic correctness and reliability failures under real traffic.

## Root Causes and Intuition

1. **Scrambled response order (`batcher.py`).** Sorting requests by `tokens` before batching reduces `<PAD>` waste and boosts throughput. However, flattening `model_fn(batch)` outputs straight into a list returns responses in *sorted* order instead of *caller* order. In production HTTP/gRPC servers, callers waiting on concurrent futures receive another user's answer—both a correctness failure and a severe data-leak incident. Restoring the original permutation via the saved index (`restored[orig_idx] = out`) or a request-ID dictionary guarantees exact order preservation regardless of how the scheduler reorders or splits batches.

2. **Dropped trailing partial batch (`queue_mgr.py`).** Calling `self._pending.clear()` and returning `None` discards `1` to `max_batch_size - 1` queued requests at the end of a window or graceful shutdown. During low-traffic periods, a single request waiting for a full batch stalls until flush and then disappears silently, triggering client timeouts and broken SLOs. A flush must snapshot `tail = list(self._pending)`, clear internal state, and return `tail` whenever it is non-empty.

3. **Unbounded token budget (`scheduler.py`).** Checking only `len(current) >= max_batch_size` treats a 10-token autocomplete request and a 150-token document prompt as identical memory costs. GPU KV-cache and activation memory scale with total tokens (and quadratically with max sequence length inside a batch). Packing requests greedily under both `len(current) <= max_batch_size` and `current_tokens + tok <= max_tokens` prevents OOM crashes. Allowing a single oversized request (`tok > max_tokens`) to run in its own singleton batch ensures the scheduler never stalls or drops requests.

## Production Failure Signature

Operators see sudden cross-user response mismatches during traffic spikes, unexplained dropped requests concentrated during low-QPS off-peak windows, and CUDA out-of-memory restarts triggered by bursts of long prompts.

## Complexity

Let `N` be the number of queued requests. Length sorting takes `O(N log N)` time and `O(N)` space. Token-budget greedy packing runs in `O(N)` time and `O(1)` extra working state. Order restoration runs in `O(N)` time and `O(N)` space. Queue enqueue and flush run in amortized `O(1)` per request.

## Prevention

Always test dynamic batchers with adversarial inputs: strictly descending request lengths, prime stream counts (never divisible by `max_batch_size`), single requests larger than `max_tokens`, and empty inputs.
