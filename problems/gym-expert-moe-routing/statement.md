# Sparse MoE Top-K Routing & Load Balancing

Mixture-of-Experts (MoE) layers route each token to only `top_k` of `E` experts, decoupling parameter count from per-token FLOPs. Implement the complete routing, capacity enforcement, dispatch/combine, and load-balancing loss in **NumPy** only.

## `moe_route_and_combine(x, gate_logits, experts, top_k=2, capacity_factor=1.25)`
- `x`: token embeddings of shape `(T, D)`.
- `gate_logits`: router logits of shape `(T, E)`.
- `experts`: sequence of `E` callables; each accepts an array `(n, D)` and returns `(n, D)`.
- `top_k`: integer with `1 <= top_k <= E`.
- `capacity_factor`: float `> 0`.

Raise `ValueError` if `x.ndim != 2`, `gate_logits.ndim != 2`, `x.shape[0] != gate_logits.shape[0]`, `len(experts) != E`, `top_k < 1`, `top_k > E`, or `capacity_factor <= 0`.

### Algorithm
1. **Softmax gating:** compute numerically stable `probs = softmax(gate_logits, axis=-1)` with shape `(T, E)`.
2. **Top-K selection & renormalization:** for each token, choose the `top_k` experts with highest probability (descending order; break ties by smaller expert index). Renormalize their `top_k` probabilities so they sum to `1.0` per token.
3. **Capacity:** set `capacity = max(1, int(math.ceil(capacity_factor * T * top_k / E)))`.
4. **Dispatch with token dropping:** iterate over tokens `t = 0 .. T - 1` and for each token its selected slots `r = 0 .. top_k - 1`. Assign `(t, r)` to expert `e` if expert `e` has received fewer than `capacity` assignments so far; otherwise **drop** it (increment `dropped_count`).
5. **Compute & combine:** for each expert `e` that received at least one assignment, call `experts[e]` once on the stacked `(n_e, D)` batch, multiply each output row by its renormalized gate weight, and accumulate into `output[t]`. Dropped assignments contribute `0`.
6. **Switch-Transformer load-balancing auxiliary loss:**
   ```text
   f[e] = (number of pre-capacity top-K selections for expert e) / (T * top_k)
   P[e] = mean(probs[:, e]) across all T tokens
   aux_loss = E * sum(f * P)
   ```
   When both `f` and `P` are uniform (`1 / E`), `aux_loss == 1.0`.

### Return value
Return a `dict` with keys:
- `"output"`: `float64` array of shape `(T, D)`
- `"aux_loss"`: Python `float`
- `"dropped_count"`: Python `int`
- `"capacity"`: Python `int`
- `"expert_counts"`: integer array of shape `(E,)` containing post-capacity counts (each `<= capacity`)

## What is tested
- Numerically stable routing under extreme logit magnitudes (`+/-1000`).
- Exact Top-K dispatch, weight renormalization, and combined output.
- Capacity overflow drops excess assignments in deterministic token order, and `sum(expert_counts) + dropped_count == T * top_k`.
- Switch-Transformer `aux_loss == 1.0` on perfectly balanced routing and `aux_loss > 1.0` (up to `E`) when routing collapses onto a single expert.
- Each expert callable is invoked only on its assigned tokens (no wasted compute on unassigned tokens).
- Invalid parameters raise `ValueError`.
