# Scrambled Batches: Dynamic Batching Order, Flush & Token Budgets

An inference server's dynamic batcher passed uniform, exact-multiple tests with short prompts. Once real traffic arrived, three production incidents hit at once:

1. Callers received answers belonging to other users' prompts whenever request lengths differed.
2. The last partial batch of requests vanished silently whenever the queue flushed.
3. Mixing several long prompts into one batch exceeded GPU memory because the scheduler ignored `max_tokens`.

## How it should behave

- `serve_requests(requests, model_fn, max_batch_size, max_tokens)` may sort requests by token length to minimize padding during inference, but it **must** return responses in the exact original order of `requests`.
- `RequestQueue.flush()` must return any remaining buffered requests as a trailing partial batch (or `None` if empty) and clear the internal buffer.
- `pack_batches(requests, max_batch_size, max_tokens)` must enforce both `len(batch) <= max_batch_size` and `sum(r["tokens"]) <= max_tokens`. If a single request exceeds `max_tokens`, place it alone in a singleton batch so it is never dropped or stalled.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repository and raises an `AssertionError` on every single-bug mutant.

### 2. Patch
Fix the bugs in `batcher.py`, `queue_mgr.py`, and `scheduler.py` while keeping all function signatures intact.
