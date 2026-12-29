## Hint 1 — Conceptual
During decoding step `t`, the new query `q_t` is allowed to attend to **every** key/value seen so far (`0..t`) — so no causal mask matrix is needed inside `cached_step`, just concatenating `(cache, new)`.

## Hint 2 — Diagnostic
Check that you concatenate along `axis=0`: `k_all = k_t if cache is None else np.concatenate([cache["k"], k_t], axis=0)`.

## Hint 3 — Implementation
Compute `scores = (q_t @ k_all.T) / np.sqrt(d)`, apply stable softmax along `axis=-1`, then return `weights @ v_all, {"k": k_all, "v": v_all}`.
