# Editorial: Groundhog Day Training Loop

## Root Causes

Three subtle randomness and state-management bugs undermine reproducibility and generalization in this training pipeline:

1. **Re-seeding inside the inner loop (`sampler.py`)**: `sample_batches` called `np.random.seed(seed)` on every iteration of the batch loop. Resetting the PRNG before every draw forces `choice` to return the exact same batch over and over, starving the optimizer of fresh gradients while mutating global NumPy state.
2. **Dropped RNG state on checkpoint (`checkpoint.py`)**: `save_checkpoint` persisted `step` and `weights` but discarded `rng.bit_generator.state`. On resume, `load_checkpoint` created a fresh generator seeded with `fallback_seed`, rewinding the random stream back to step zero instead of continuing from step `pause_at`.
3. **Shared permutation prefix (`splitter.py`)**: `split_train_val` sliced `train_idx = perm[:n_train]` and `val_idx = perm[:n_val]`. Because both slices start at index `0`, every single validation index also appears inside the training set, giving complete validation leakage.

## Mathematical Intuition

A pseudorandom number generator is a deterministic state machine `s_{k+1} = T(s_k)` with output function `x_k = g(s_k)`.

- When `sample_batches` re-seeds inside the loop, it clamps `s_k = s_0` for all `k`, collapsing the empirical gradient estimator onto a single fixed mini-batch `B_0` instead of an unbiased expectation over the training distribution.
- Exact checkpoint resume requires serializing the full state tuple `(step, weights, s_k)` so that `T` continues at `s_{k+1}` rather than restarting at `s_0`. Without `s_k`, the post-resume trajectory is statistically correlated with the pre-pause data order and cannot reproduce an uninterrupted run.
- For a valid holdout estimate, `train` and `val` must form a partition of `{0, 1, ..., N - 1}`: `train ∩ val = ∅` and `train ∪ val = {0, ..., N - 1}`. When `val ⊆ train`, validation loss tracks training memorization rather than generalization error.

## Production Failure Signature

In real training stacks, these defects show up as:

- Suspiciously low training loss that plateaus quickly with high validation error (inner-loop re-seeding).
- Identical batch hashes logged across consecutive steps.
- Preempted spot-instance jobs whose loss curve jumps discontinuously right after a checkpoint restore (dropped RNG state).
- Near-100% validation accuracy within one epoch coupled with poor real-world holdout performance (overlapping train/val permutation slices).

## Complexity

Generating a single permutation of size `N` takes `O(N)` time and space. Sampling `M` batches of size `B` without replacement takes `O(M * B)` time using a persistent generator (or `O(N)` per epoch when iterating slices of a shuffled array). Deep-copying `bit_generator.state` is `O(1)`—just a few integer words for PCG64.

## Prevention

- Never call global `np.random.seed(...)` inside helper functions; pass explicit `np.random.Generator` instances created once at the entrypoint.
- Always include RNG states (Python `random`, NumPy `bit_generator.state`, PyTorch/JAX CPU & CUDA states) in checkpoint schemas and test that `pause/resume == continuous` bit-for-bit.
- Add an automated invariant test after every dataset split: assert `set(train).isdisjoint(val)` and `len(train) + len(val) == N`.
- Log a digest of the first few batch IDs every N steps so repeated batches trip alerts immediately.
