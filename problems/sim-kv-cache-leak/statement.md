# The KV Cache That Ate the Context

An LLM serving prototype passed a single short-prompt smoke test, then ran into three production incidents:

1. Under long prompts, the KV cache kept growing past `max_len` until memory spiked.
2. Token-by-token decoding disagreed with full-sequence prefill because newly decoded tokens received the wrong positional encodings.
3. Sending a second request to the same `RequestDecoder` produced different logits than a fresh decoder, leaking the previous user's context into the new response.

## How it should behave

- `KVCache.append(k_new, v_new)` must keep at most `self.max_len` entries by evicting the oldest tokens (retaining the most recent `max_len` rows of `k` and `v`), while tracking `total_seen`.
- `apply_position_offset(x, start_pos)` must generate positional indices from `start_pos` to `start_pos + seq_len - 1`, so incremental cached decoding matches full-sequence prefill.
- `RequestDecoder.decode(prompt_tokens, max_new_tokens)` must clear `self.cache` at the start of every request so separate requests are completely isolated.

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an `AssertionError` on each single-bug version.

### 2. Patch
Fix the three bugs in `cache.py`, `attention.py`, and `decoder.py` without changing `model.py` or public method signatures.
