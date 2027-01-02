# The Experts That Nobody Used

A Mixture-of-Experts (MoE) layer passed its initial shape test when `top_k == n_experts` and `capacity_factor == 10.0`. Under realistic sparse routing, three problems appeared:

1. Routing collapsed onto a single expert because the load-balancing auxiliary loss never contributed to the training objective.
2. When `top_k < n_experts`, expert output contributions shrank because gating weights no longer summed to 1.0.
3. When an expert hit its token capacity limit, overflowed tokens were replaced with zero vectors instead of flowing through the residual connection.

## How it should behave

- `total_loss(task_loss, router_probs, selected_indices, n_experts, aux_weight)` must return `task_loss + aux_weight * compute_aux_loss(...)`.
- `top_k_weights(probs, k)` must renormalize each token's top-k gating weights so that every row sums to `1.0`.
- In `MoELayer.forward(x, capacity_factor)`, any token dropped because all of its chosen experts exceeded capacity must retain its residual input `x` (`out = x + expert_out`, never zeroed out).

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an `AssertionError` on each single-bug version.

### 2. Patch
Fix the three bugs in `router.py`, `dispatch.py`, and `moe_layer.py` without changing `experts.py` or public signatures.
