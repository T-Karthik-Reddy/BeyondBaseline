## Hint 1 — Conceptual
Gradient accumulation over `K` microbatches of size `B` should compute the **average** gradient across the `K * B` samples: `(1 / K) * Σ ∇L_k`. Without dividing by `K`, the effective learning rate is multiplied by `K`.

## Hint 2 — Diagnostic
Check three invariants in `run_diagnosis()`:
1. With `dropout_p=0.0`, compare 1 accumulated step (`accum_steps=4`, `batch_size=8`) against 1 full-batch step (`accum_steps=1`, `batch_size=32`) — weights and gradients must match closely.
2. Call `model.eval()` and run `model.forward(X, rng=...)` twice with different RNG seeds — outputs must be identical and match `dropout_p=0.0`.
3. Step the scheduler across 8 microbatches with `accum_steps=4` (`is_update_step` True only at indices 3 and 7) — `scheduler.current_step` must equal `2`, not `8`.

## Hint 3 — Implementation
- In `model.py`: set `self.training = False` inside `eval()` and guard dropout with `if self.training and self.dropout_p > 0.0:`.
- In `scheduler.py`: check `if is_update_step:` before incrementing `self.current_step`.
- In `trainer.py`: divide each accumulated gradient array by `micro_count` (or scale each microbatch gradient by `1.0 / accum_steps`) right before updating `model.params`.
