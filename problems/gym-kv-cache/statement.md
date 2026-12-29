# KV-Cache Equivalence

Implement incremental autoregressive attention with a **KV cache** using **NumPy** only:

1. `full_causal_attention(Q, K, V) -> np.ndarray`
   - Computes full causal scaled dot-product attention over a sequence `(T, D)`.
2. `cached_step(q_t, k_t, v_t, cache) -> tuple[np.ndarray, dict]`
   - Processes a single new token step: `q_t`, `k_t`, `v_t` each have shape `(1, D)`.
   - `cache` is either `None` (first token) or `{"k": np.ndarray, "v": np.ndarray}` of shape `(t-1, D)`.
   - Appends `k_t` and `v_t` to the cache along axis `0`, computes attention of `q_t` against all cached keys/values up to step `t`, and returns `(out_t, new_cache)` where `out_t` has shape `(1, D)`.

## Invariant Tested
- Running `cached_step` token-by-token for `t = 0..T-1` must match `full_causal_attention(Q, K, V)` **numerically identically** (`atol = 1e-8`).
- Cache grows by exactly 1 row per decoding step (`cache["k"].shape == (t, D)`).
