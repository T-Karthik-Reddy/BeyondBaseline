## Hint 1: Conceptual
A KV cache is a bounded, per-request sliding window paired with a monotonic position counter. When any of those three invariants breaks (bounded size, monotonic position offset, per-request isolation), inference fails silently.

## Hint 2: Diagnostic
Write three focused checks:
1. Append more than `max_len` tokens into `KVCache` and assert `len(cache) == max_len`.
2. Call `apply_position_offset(x, start_pos=0)` and `apply_position_offset(x, start_pos=3)` on identical input and assert they differ.
3. Call `decoder.decode(...)` twice on a reused decoder and compare the second output with a brand-new `RequestDecoder`.

## Hint 3: Implementation
- In `cache.py`, slice `self.k = self.k[-self.max_len:]` and `self.v = self.v[-self.max_len:]` when length exceeds `self.max_len`.
- In `attention.py`, change `np.arange(0, seq_len, ...)` to `np.arange(start_pos, start_pos + seq_len, ...)`.
- In `decoder.py`, call `self.cache.clear()` at the beginning of `decode()`.
