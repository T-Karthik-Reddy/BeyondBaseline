# Editorial: Global L2 Gradient Norm Clipping

## Core Intuition & Math

Deep networks, RNNs, and transformers can suffer exploding gradients that overshoot the loss basin and produce `NaN` weights. Global L2 clipping treats all parameter gradients as one concatenated vector and computes its Euclidean norm:

`total_norm = √(Σᵢ Σ gᵢ²)`

If `total_norm > max_norm`, every tensor is multiplied by the same scalar:

`scale = max_norm / (total_norm + 1e-6)`

Uniform scaling preserves the exact update **direction** in parameter space while capping magnitude just below `max_norm`. By contrast, independent per-element value clipping distorts direction and biases optimization.

## Algorithm Walkthrough

1. **Global squared norm:** Sum `float(np.sum(g * g))` across all arrays in `grads`, then take a single `np.sqrt(...)`. One global norm guarantees the combined step vector stays bounded.
2. **Conditional scaling:**
   - If `total_norm > max_norm`, return `[g * scale for g in grads], total_norm`.
   - Otherwise, return `[g.copy() for g in grads], total_norm`.
3. **Immutability:** Both branches return new arrays, leaving the caller's `grads` unmodified.

## Complexity

Let `P` be the total scalar parameter count across all tensors.

- **Time:** `O(P)`—one reduction pass and one scale/copy pass.
- **Space:** `O(P)` for the returned array copies (in-place training loops avoid this allocation).

## Edge Cases & Numerical Pitfalls

- **Why `+ 1e-6`?** Matches PyTorch's `clip_grad_norm_`, avoiding zero division when `max_norm = 0.0` and preventing rounding from leaving the clipped norm slightly above `max_norm`.
- **Overflow in `g * g`:** Large `float32`/`float16` gradients overflow to `inf`, producing `total_norm = inf` and `scale = 0.0`. Mixed-precision trainers reduce in `float32`/`float64`.
- **Empty or zero `grads`:** `total_norm` is `0.0`; the unclipped branch returns `([], 0.0)` or zero-array copies.
- **`NaN` propagation:** Because `NaN > max_norm` is `False`, a `NaN` gradient passes through silently; detect non-finite norms explicitly before stepping.

## Production Lessons

Always log the pre-clip `total_norm`—it is a primary diagnostic for exploding losses, bad batches, and learning-rate spikes. Because clipping triggers a global nonlinear scaling step, pair it with warmup so early unstable batches do not freeze progress. In distributed training (DDP/FSDP), `all_reduce` the squared norm across shards before scaling so every rank applies the identical factor. For very large models, compute norms in `float32` while storing weights in `bf16`/`fp16` to avoid precision loss in the sum of squares.
