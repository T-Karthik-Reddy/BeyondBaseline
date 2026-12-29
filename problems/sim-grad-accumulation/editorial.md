# Editorial: Gradient Accumulation, Eval Mode & Scheduler Synchronization

These three bugs frequently appear together in custom training loops and AI-generated PyTorch/NumPy trainers:

1. **Unscaled gradient accumulation (`trainer.py`)**: Cross-entropy loss averages over the microbatch size `B`. Summing gradients across `K` microbatches yields `K * ∇L_full` rather than `∇L_full`. Dividing the accumulated gradients by `K` (or scaling each microbatch loss/grad by `1 / K`) restores exact mathematical equivalence with a full batch of size `K * B` (when no batch-dependent layers like BatchNorm are present).
2. **Dropout left active in `eval()` (`model.py`)**: Inverted dropout multiplies surviving activations by `1 / (1 - p)` during training so that no scaling is needed at inference time. If `eval()` fails to disable dropout, validation predictions become stochastic and artificially noisy.
3. **Stepping the LR scheduler per microbatch (`scheduler.py`)**: Learning rate schedules are defined over **optimizer steps**, not microbatches. Calling `scheduler.step()` on every microbatch compresses a 100-step cosine decay into `100 / K` optimizer steps, causing premature convergence stagnation.
