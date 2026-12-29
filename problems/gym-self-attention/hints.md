## Hint 1 — Conceptual
Multiply `Q @ swapaxes(K, -1, -2)` and divide by `sqrt(D_k)` so dot-product variance stays near `1` regardless of head dimension.

## Hint 2 — Diagnostic
Apply the causal mask with `np.tril(np.ones((t_q, t_k), dtype=bool))` **before** softmax. Masking after softmax breaks row-sum conservation!

## Hint 3 — Implementation
Subtract `np.max(scores, axis=-1, keepdims=True)` before `np.exp(...)` so softmax remains numerically stable even with `-1e9` masked entries.
