# The Training Run That Changed After a Restart

Your team trains on cheap machines that can be stopped at any time, so the job saves checkpoints. Runs that were interrupted end up with worse models, and nobody can reproduce them. Nothing crashes, and the weights look right just after loading.

## How it should behave

- Training for 60 steps gives **exactly** the same weights as training for some steps, saving, restoring into a new `Trainer` and training for the rest. This holds wherever the run was interrupted, including in the middle of an epoch.
- `train(10)` followed by `train(20)` is the same as `train(30)`.
- A checkpoint is a snapshot. Training further never changes it, and it can be restored more than once.

A new `Trainer` always gets the same data and settings as the old one. The checkpoint only has to hold what **changes** during training.

## Files

| File | Purpose |
|---|---|
| `trainer.py` | The training loop |
| `optimizer.py` | SGD with momentum |
| `loader.py` | Shuffled mini-batches |
| `checkpoint.py` | `save_checkpoint` and `restore_checkpoint` |
| `schedule.py`, `task.py` | Learning rate schedule and a small dataset. Both are correct, do not change them |

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an error on each version that contains one of the four bugs.

### 2. Patch
Fix the bugs. Keep the function and class signatures. Uninterrupted training must give the same weights as it does now.
