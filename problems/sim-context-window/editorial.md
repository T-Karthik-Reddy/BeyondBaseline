# Editorial: Exact Checkpointing and Deterministic Resume

## Why Restored Runs Silently Diverge

Preemptible training jobs fail silently when a checkpoint saves only model weights. Right after loading, the weights match the interrupted run bit-for-bit, so naive checks pass—yet the final model diverges and cannot be reproduced. Each of the four mutants omits a distinct piece of mutable training state:

1. **Lost momentum (`lost-momentum`, `optimizer.py`):** Dropping the velocity buffer resets `self.velocity` to zeros on restore. Early post-resume steps take smaller updates in the wrong direction. In adaptive optimizers like Adam, losing first/second moments and step counters causes even larger gradient spikes.
2. **Lost cursor (`lost-cursor`, `loader.py`):** Saving only `epoch` forces every resume to restart at index `0` of that epoch's permutation. Rows near the beginning are trained twice while tail rows under frequent preemption may never be seen.
3. **Schedule restart (`schedule-restart`, `trainer.py`):** Passing the local loop index to `learning_rate(...)` restarts the warmup curve on every call to `train(n_steps)` and on every resume.
4. **Live reference (`live-reference`, `checkpoint.py`):** Storing direct references to NumPy arrays that `optimizer.update` modifies in place means training forward silently overwrites the "saved" snapshot.

## Exact Solution Walkthrough

The rule is simple: a checkpoint must hold an isolated snapshot of *every* state variable that changes during training.

- **`optimizer.py`:** Expose `beta` and `velocity` in `state_dict()` and restore both in `load_state_dict()`.
- **`loader.py`:** Save both `epoch` and `cursor`. Because `self.order` is deterministically generated from `np.random.default_rng([self.seed, epoch]).permutation(self.n_rows)`, `load_state_dict()` rebuilds the exact epoch permutation and jumps directly to `cursor`.
- **`trainer.py`:** Drive `learning_rate(self.step)` from persistent `self.step` rather than the loop variable, incrementing `self.step` after each update so `train(10)` followed by `train(20)` matches `train(30)`.
- **`checkpoint.py`:** Wrap both `save_checkpoint` and `restore_checkpoint` in `copy.deepcopy(...)`. Deep-copying on save guarantees subsequent training never mutates the snapshot; deep-copying on restore guarantees a single checkpoint can be restored multiple times independently.

## Complexity and Tradeoffs

Storing `(epoch, cursor)` instead of the full shuffled index array reduces loader checkpoint size from `O(N)` to `O(1)`, trading one permutation rebuild (`O(N)`) on resume. Deep-copying the checkpoint adds `O(P)` memory (for `P` parameters and optimizer states), which is acceptable in memory and matches the isolation that disk serialization provides automatically.

## Testing and Production Lessons

Checking weights immediately after restore catches none of these four bugs. A single end-to-end test that trains uninterrupted, saves mid-epoch, **continues training the original trainer**, restores into a fresh `Trainer`, finishes the remaining steps, and asserts exact weight equality catches all four mutants simultaneously. In production pipelines, also serialize RNG states (for dropout and data augmentation), mixed-precision `GradScaler` state, and any EMA weight buffers.
