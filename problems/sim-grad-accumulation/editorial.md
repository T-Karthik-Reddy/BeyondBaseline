# Editorial: Gradient Accumulation, Eval Mode & Scheduler Synchronization

These three failures routinely pass smoke tests on tiny single-step runs yet silently corrupt longer training pipelines. Each breaks a different contract of the optimization loop: gradient scaling, mode gating, or step accounting.

## Root Causes & Math

1. **Unscaled gradient accumulation (`unscaled-accum`, `trainer.py`)**: Cross-entropy loss averages over the microbatch size `B`, producing `∇L_micro = (1 / B) · Σ ∇ℓ_i`. When `K` microbatches are summed without dividing by `K`, the accumulated gradient equals `K · ∇L_full` instead of `∇L_full`. With SGD, the effective step size inflates by `K×` (4× here), causing loss oscillation, overshoot, or divergence when increasing `accum_steps`.
2. **Dropout active during evaluation (`dropout-in-eval`, `model.py`)**: Inverted dropout multiplies surviving hidden activations by `1 / (1 - p)` during training so expected magnitude matches inference with identity scaling. In the mutant, `eval()` is a no-op that leaves `self.training = True`, injecting Bernoulli noise (`p = 0.25`) into validation passes. Repeated evaluations on identical inputs yield different logits and artificially inflated loss.
3. **Scheduler stepping per microbatch (`scheduler-per-microstep`, `scheduler.py`)**: Cosine decay is defined over optimizer updates: `progress = min(1, current_step / total_opt_steps)` and `lr = min_lr + 0.5 · (base_lr - min_lr) · (1 + cos(π · progress))`. Advancing `current_step` on every microbatch compresses the entire schedule by a factor of `K`, collapsing `lr` to `min_lr` `K×` too early and stalling convergence.

## Solution Walkthrough

- **`trainer.py`**: Track `micro_in_window` inside each accumulation window. Flush on either `micro_in_window == accum_steps` or `is_last_batch`, scale the update by `inv_count = 1.0 / micro_in_window`, zero `grad_acc` in place, increment `opt_steps`, and notify the scheduler with `on_microbatch(True)`. On non-update microbatches, call `on_microbatch(False)`.
- **`model.py`**: Ensure `train()` sets `self.training = True` and `eval()` sets `self.training = False`. Gate inverted dropout strictly behind `if self.training and self.dropout_p > 0.0:` in both `forward` and `loss_and_grads`.
- **`scheduler.py`**: Increment `self.current_step` inside `on_microbatch` **only** when `is_update_step` is `True`.

## Complexity & Tradeoffs

Accumulation maintains one buffer per parameter tensor (`O(|θ|)` extra memory) and adds `O(K)` microbatch forward/backward passes per optimizer update. Its exact equivalence to a full batch of size `K · B` holds for linear/ReLU/LayerNorm models but breaks for batch-dependent ops like BatchNorm unless running statistics or ghost-batch semantics are handled separately.

## Edge Cases & Diagnostic Pitfalls

- **Trailing partial windows**: When dataset size `N` is not divisible by `micro_batch_size · accum_steps`, dividing by the fixed `accum_steps` instead of `micro_in_window` underweights the final update. Using `micro_in_window` avoids that bias.
- **Deterministic eval checks**: In `test_diagnosis.py`, compare two `eval()` passes with different RNG seeds (must be bitwise identical) rather than reusing a single seeded generator, which masks `dropout-in-eval`.

## Production Lesson

Write explicit unit invariants for custom trainers: verify that `K` accumulated microbatches match one full-batch step in gradient norm, `eval()` outputs are seed-invariant, and `scheduler.current_step` equals `opt_steps` after an epoch.
