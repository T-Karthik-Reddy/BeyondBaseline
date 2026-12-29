# Self-Attention with Causal Masking

Implement `scaled_dot_product_attention(Q, K, V, causal=False, mask=None)` using **NumPy** only:

- `Q`: shape `(..., T_q, D_k)`
- `K`: shape `(..., T_k, D_k)`
- `V`: shape `(..., T_k, D_v)`
- `causal`: if `True`, token position `i` may only attend to positions `j <= i` (future positions masked to `-1e9` / `-inf` before softmax).
- `mask`: optional boolean array broadcastable to `(..., T_q, T_k)` where `True` = **keep** and `False` = **mask out**.

Return `(output, weights)`:
- `output`: shape `(..., T_q, D_v)`
- `weights`: shape `(..., T_q, T_k)` (rows sum to `1.0` and future weights are strictly `0.0` when `causal=True`).

## Invariants Tested
- Exact `1 / sqrt(D_k)` scaling.
- Row-sum conservation (`weights.sum(axis=-1) == 1.0`).
- Zero leakage from future tokens when `causal=True` (perturbing `K[t+1:]`/`V[t+1:]` cannot change `output[t]`).
- Handles large logits stably without overflow/NaN.
