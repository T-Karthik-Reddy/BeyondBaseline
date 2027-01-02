## Hint 1: Conceptual
Sparse MoE layers rely on three invariants: balanced routing gradients (aux loss), scale-preserving gating (renormalized top-k weights), and safe capacity overflow (residual pass-through).

## Hint 2: Diagnostic
Write one assertion per invariant:
1. Pass a heavily collapsed router probability distribution into `total_loss()` with nonzero `aux_weight` and confirm the loss increases.
2. Pass a multi-expert probability vector into `top_k_weights(probs, k=2)` and assert each row sums to `1.0`.
3. Overload a single expert with a small `capacity_factor` and confirm dropped tokens equal their original input `x`.

## Hint 3: Implementation
- In `router.py`, return `float(task_loss + aux_weight * aux)`.
- In `dispatch.py`, divide `raw_weights` by `np.sum(raw_weights, axis=-1, keepdims=True)` (guarding against a zero denominator).
- In `moe_layer.py`, remove `out[dropped_mask] = 0.0` so `out = x + expert_out` preserves dropped tokens.
