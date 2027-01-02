# Editorial: Sparse MoE Top-K Routing & Load Balancing

Sparse Mixture-of-Experts (MoE) architectures scale model capacity by replacing a dense feed-forward network with `E` parallel expert networks and activating only `top_k` experts per token. The router's job is both algorithmic (dispatch and combine) and statistical (preventing router collapse).

## Gating, Capacity, and Load Balancing
First, the router converts logits `(T, E)` to probabilities using row-wise stabilized softmax. For each token, we keep the top-`k` experts and renormalize their probabilities to sum to `1.0`. Renormalization guarantees that every non-dropped token receives a convex combination of expert outputs, stabilizing activation scale regardless of how many experts exist.

Next, fixed-size hardware buffers (TPUs/GPUs) require an explicit expert capacity:

```text
capacity = max(1, ceil(capacity_factor * T * top_k / E))
```

In this deterministic formulation, tokens are processed in order `t = 0 .. T - 1` and slot order `r = 0 .. top_k - 1`. If an expert's buffer is full, excess assignments are dropped (leaving zero contribution in the combined output; in real Transformers, a residual connection preserves the token representation).

Finally, the Switch-Transformer auxiliary loss penalizes uneven routing:

```text
f[e] = count_pre_capacity[e] / (T * top_k)
P[e] = mean_t probs[t, e]
aux_loss = E * sum_e (f[e] * P[e])
```

By Cauchy-Schwarz and the simplex constraint `sum(f) = sum(P) = 1`, uniform routing achieves `aux_loss = 1.0`. If all tokens collapse onto one expert with probability `1.0`, `aux_loss = E`. During training, gradients flow through `P` (since `f` is discrete/non-differentiable), nudging the router back toward balanced utilization.

## Complexity Analysis
- **Softmax + Top-K selection:** `O(T * E)` time (or `O(T * E log E)` with full argsort; acceptable for typical `E` between 4 and 256).
- **Dispatch & combine:** `O(T * top_k * D)` plus expert compute `sum_e O(n_e * cost_expert)` where `sum_e n_e <= T * top_k`.
- **Auxiliary loss:** `O(T * E)` using `np.bincount` with native `np.intp` indices (critical for 32-bit Pyodide compatibility).

## Edge Cases
- **Extreme logits:** Logits like `+1000` or `-1000` overflow `exp` without max-shifting. Always subtract `row_max` before exponentiating.
- **Exact capacity boundary:** When `T * top_k * capacity_factor / E` is an integer, ensure floating-point noise does not accidentally add an extra slot (or stay consistent with `math.ceil`).
- **Empty experts:** An expert may receive 0 tokens under skewed routing. Never call `experts[e](np.empty((0, D)))` unconditionally; skip experts with zero assigned tokens.
- **Pre-capacity vs post-capacity `f`:** Computing `f` from pre-capacity selections reflects the router's true intent even when tokens are dropped.

## Production Pitfalls
- **Token-order bias under dropping:** Always iterating from `t = 0` drops tokens near the end of long sequences disproportionately. Production systems randomize token priority or use capacity-free grouped GEMM kernels (e.g., MegaBlocks) and auxiliary-loss-free bias balancing (e.g., DeepSeek-V3).
- **Forgetting renormalization after Top-K:** Skipping renormalization causes the combined output magnitude to shrink as `E` grows.
- **Dropping residual skip connections:** In a full MoE block, dropped tokens rely on the residual connection `x + moe(x)` to avoid becoming zero vectors.

## Alternative Formulation
The alternative solution uses `np.argpartition` for selection followed by sorting the top-`k` slice, and uses plain Python dictionaries/lists instead of vectorized masks to group tokens per expert before calling each expert callable once.
