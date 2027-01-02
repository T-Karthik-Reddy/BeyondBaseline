## Hint 1: Conceptual
Test three scenarios that uniform batches hide: mixed token lengths, a stream whose length is not a multiple of `max_batch_size`, and a batch whose combined tokens exceed `max_tokens`.

## Hint 2: Diagnostic
- Send `[80, 10, 40]` tokens to `serve_requests` and verify returned IDs match input order.
- Push 5 requests through `drain_queue_batches(..., max_batch_size=3)` and check all 5 IDs are emitted.
- Call `pack_batches` with three 60-token requests and `max_tokens=100`.

## Hint 3: Implementation
- In `batcher.py`, scatter each batch output back to `restored[orig_idx]` using the saved original index (or a request-ID map).
- In `queue_mgr.py`, copy `list(self._pending)` before calling `self._pending.clear()` and return it when non-empty.
- In `scheduler.py`, track `current_tokens` and start a new batch whenever `current` is non-empty and `current_tokens + req["tokens"] > max_tokens`.
