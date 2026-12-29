# Audit the AI: Gradient Accumulation & Eval Mode

An AI-generated NumPy training pipeline passes a basic smoke check, yet production runs fail in three subtle ways:
1. Increasing `accum_steps` from `1` to `4` causes effective gradient magnitudes to blow up instead of matching a `4x` larger full batch.
2. Repeated `eval()` validation passes on the exact same batch return **different** probabilities and inflated loss.
3. Training stalls early because the cosine learning rate decays to `min_lr` `accum_steps` times too fast.

## Your Tasks

### 1. Diagnosis — `test_diagnosis.py`
Implement `run_diagnosis()` in `test_diagnosis.py` (with zero required arguments):
- Must **pass** on the clean reference codebase.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `unscaled-accum` (`trainer.py`)
  2. `dropout-in-eval` (`model.py`)
  3. `scheduler-per-microstep` (`scheduler.py`)

### 2. Patch — Fix All 3 Modules
- **`model.py`**: Ensure `eval()` sets `self.training = False` and `train()` sets `self.training = True`, and that inverted dropout is applied **only** when `self.training` is `True` and `self.dropout_p > 0`. Evaluation mode must be deterministic and apply identity scaling.
- **`scheduler.py`**: Ensure `CosineDecayScheduler.on_microbatch(is_update_step)` advances `self.current_step` **only** when `is_update_step` is `True` (once per optimizer update, not per microbatch).
- **`trainer.py`**: Normalize accumulated gradients by the number of microbatches in the accumulation window (`grad / count`) before applying the SGD update, and flush any trailing partial window cleanly.
