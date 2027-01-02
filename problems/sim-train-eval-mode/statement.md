# The Model That Forgot How to Validate

A training job looked healthy on a tiny smoke test with dropout disabled and `model.eval()` called manually. In production training runs, three symptoms appeared:

1. Calling `evaluate(model, x_val, y_val)` twice on the exact same validation batch returned different losses.
2. Running evaluation on a shifted validation distribution permanently drifted the model's `BatchNorm1d` running statistics.
3. After `run_validation_cycle()` completed, the model and its layers remained stuck in evaluation mode for subsequent training epochs.

## How it should behave

- `evaluate(model, x, y)` must run the forward pass with the model and all layers in eval mode (`training = False`), produce deterministic predictions matching an eval-mode forward pass, and restore the caller's original training flags afterward.
- `BatchNorm1d.forward(x)` must update `running_mean` and `running_var` **only** when `self.training` is `True`. During evaluation (`self.training` is `False`), it must normalize using the frozen running statistics without mutating them.
- `eval_mode(model)` must enter eval mode for the duration of the `with` block and restore the previous `model.training` and per-layer `training` flags on exit (even if an exception is raised).

## Your tasks

### 1. Diagnosis: `test_diagnosis.py`
Write `run_diagnosis()` so that it passes on the fixed repo and raises an `AssertionError` on each single-bug version.

### 2. Patch
Fix the three bugs across `evaluator.py`, `layers.py`, and `trainer.py` while keeping public signatures intact.
