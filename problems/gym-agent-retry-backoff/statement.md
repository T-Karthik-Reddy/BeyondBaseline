# Agent Tool Retry with Exponential Backoff

Implement `call_with_retry(fn, max_retries=3, base_delay=0.5, max_delay=4.0)` returning `(result, delays)`.
- Retry **only** on `TimeoutError` or `ConnectionError`.
- Re-raise any other exception (e.g., `ValueError`) immediately with zero retries.
- Delay before retry `attempt` (0-indexed) is `min(max_delay, base_delay * (2 ** attempt))`. Record delays instead of actually sleeping.
- Call `fn` at most `max_retries + 1` times. If the last call also fails, raise its error.
