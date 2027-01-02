# Editorial: The Experts That Nobody Used

Mixture-of-Experts layers fail silently when tested with dense routing (`top_k == n_experts`) and generous capacity. Every defect in this incident only surfaces when routing becomes sparse and experts contend for tokens—the exact regime MoE exists to serve.

## Root Causes

**1. Load-balancing auxiliary loss ignored (`router.py`).**
`total_loss()` computed the Switch-style auxiliary loss `aux = n_experts * sum(f_i * P_i)` into an unused local variable and returned `task_loss` alone. Here `f_i` is the fraction of tokens dispatched to expert `i` and `P_i` is the mean router probability assigned to expert `i`. Under uniform routing (`f_i = P_i = 1 / N`), `aux = 1.0`. Under complete collapse onto one expert (`f_0 = 1, P_0 -> 1`), `aux -> N`. Without adding `aux_weight * aux` to the objective, the router enters a self-reinforcing feedback loop: the first expert to improve slightly receives more tokens, trains faster, attracts even more tokens, and starves all other experts.

**2. Unnormalized top-k gating weights (`dispatch.py`).**
After selecting the top-k experts from the full softmax distribution, `top_k_weights()` returned the raw probabilities without renormalizing them. When `k < n_experts`, the dropped tail probabilities disappear, so `sum(weights) < 1.0`. For example, with `n_experts = 8` and `top_k = 2`, a nearly uniform router yields weights summing to roughly `0.25`. This shrinks the variance of the expert branch by an arbitrary factor that changes per token, destabilizing residual streams and distorting layer-norm statistics downstream.

**3. Dropped tokens lost their residual connection (`moe_layer.py`).**
When an expert reached its per-expert token capacity, overflowed tokens received no expert computation—which is standard in capacity-bounded MoE implementations. However, the buggy line `out[dropped_mask] = 0.0` wiped out the entire hidden state including the residual skip connection `x`. Instead of gracefully degrading to an identity layer for overflowed tokens, the model destroyed their representation completely, causing sudden perplexity spikes and gradient discontinuity on batches with skewed routing.

## Production Failure Signature

In distributed MoE training, this combination produces a classic signature:
- One or two experts hit 100% capacity while the rest idle near 0% utilization (ignored aux loss).
- Activation norms after the MoE sublayer fluctuate wildly as router entropy changes during warmup (unnormalized top-k weights).
- Rare or hard tokens that overflow capacity experience sudden loss spikes and dead gradients (dropped residual).

## Complexity and Performance

Adding `aux_weight * aux` costs `O(n_tokens * n_experts)` reduction work already computed during routing. Renormalizing top-k weights adds only `O(n_tokens * k)` divisions. Preserving `out = x + expert_out` removes the masking write altogether, leaving asymptotic cost unchanged at `O(n_tokens * k * d * hidden_dim)` for active dispatches.

## Prevention

1. Always test `MoELayer` with `top_k < n_experts` and a tight `capacity_factor < 1.0` that guarantees token drops.
2. Assert `np.allclose(weights.sum(axis=-1), 1.0)` inside dispatch unit tests and monitor per-expert utilization histograms and `aux_loss` separately in training dashboards.
3. Verify that an overflowed token passes through the MoE block as an exact identity (`out[t] == x[t]`).
