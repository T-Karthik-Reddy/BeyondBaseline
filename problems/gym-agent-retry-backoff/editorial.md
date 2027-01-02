# Editorial: Agent Tool Retry with Exponential Backoff

## Core Intuition & Math

Agent tool calls face flaky networks, rate limits, and transient server stalls. Tight retry loops trigger thundering herds that prolong outages. Exponential backoff spaces retries apart while capping total wait:

`delay(attempt) = min(max_delay, base_delay × 2^(attempt))`

With 0-indexed `attempt`, defaults `base_delay = 0.5` and `max_delay = 4.0` yield `0.5, 1.0, 2.0, 4.0, ...`.

Equally crucial is **selective retrying**: transient transport errors (`TimeoutError`, `ConnectionError`) may succeed on replay, whereas deterministic errors (`ValueError`, bad arguments, auth failures) must fail fast without burning quota or latency.

## Algorithm Walkthrough

1. **Initialize log:** Create `delays = []` to record scheduled waits without actually sleeping (keeping execution deterministic and testable).
2. **Bounded loop:** Iterate `for attempt in range(max_retries + 1)`—allowing 1 initial call plus up to `max_retries` retries.
3. **Call and classify exceptions:**
   - Return `fn(), delays` on success.
   - Catch **only** `(TimeoutError, ConnectionError)`.
   - When `attempt == max_retries`, execute a bare `raise` to preserve the original exception and traceback without appending a trailing delay.
   - Otherwise, append `min(max_delay, base_delay * (2 ** attempt))` to `delays` and retry.
   - Non-retryable exceptions bypass `except` and propagate immediately with zero retries.

## Complexity

Let `R = max_retries`.

- **Time:** `O(R)` wrapper overhead (excluding `fn()` runtime and real sleep time).
- **Space:** `O(R)` for the `delays` list.

## Edge Cases & Numerical Pitfalls

- **`max_retries = 0`:** Runs `fn` once. Success returns `(result, [])`; retryable failure re-raises immediately with `delays = []`.
- **No trailing delay:** Appending after the `attempt == max_retries` check guarantees `len(delays) ≤ max_retries`.
- **Exception hierarchy:** Catching `ConnectionError` also catches subclasses like `BrokenPipeError` and `ConnectionResetError`, while rejecting unrelated `OSError` or `ValueError` exceptions.
- **Exponent overflow:** For huge `max_retries` (`> 1024`), `base_delay * (2 ** attempt)` overflows Python float conversion. Iterative doubling (`delay = min(max_delay, delay * 2)`) avoids large integer powers.

## Production Lessons

Production retry layers add **jitter** (e.g., `uniform(0, delay)`) so thousands of recovering clients do not retry in lockstep, plus **idempotency keys** so replaying a timed-out mutating tool call cannot duplicate side effects. Combine retries with an overall deadline budget and honor server `Retry-After` headers.
