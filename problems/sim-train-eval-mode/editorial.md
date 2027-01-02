# Editorial: The Model That Forgot How to Validate

All three bugs stay completely hidden behind a naive smoke test that disables dropout, calls `model.eval()` manually before evaluation, and never resumes training afterward. In real deep learning pipelines, each bug corrupts either metrics, model weights, or training dynamics in a subtle way that is notoriously hard to spot from a single loss curve.

## Root Causes

**1. Evaluation ran in training mode (`evaluator.py`).**
`evaluate()` called `model.forward(x)` directly without switching the model into eval mode. When invoked from a training loop where `model.training` is `True`, `Dropout` stayed active—randomly zeroing activations and rescaling survivors by `1 / (1 - rate)`—and `BatchNorm1d` normalized using the current validation batch mean and variance instead of the learned running statistics. Validation loss became non-deterministic and artificially depended on validation batch size and ordering.

**2. Running statistics mutated during evaluation (`layers.py`).**
`BatchNorm1d.forward()` executed the exponential moving average update:
- `running_mean = (1 - momentum) * running_mean + momentum * batch_mean`
- `running_var = (1 - momentum) * running_var + momentum * batch_var`

unconditionally, outside the `if self.training:` branch. Even when callers faithfully called `model.eval()`, evaluating on a shifted holdout split or a single-sample canary batch silently overwrote the model's inference statistics with validation data—a form of evaluation-to-serving data leakage.

**3. Missing state restoration in `eval_mode()` (`trainer.py`).**
The `eval_mode(model)` context manager switched the model into eval mode on entry but never saved or restored the previous `training` flags on exit. Once `run_validation_cycle()` ran after epoch 1, every subsequent training epoch ran with Dropout disabled and BatchNorm frozen. The model appeared to train faster (or overfit immediately) because regularization and batch normalization updates had been silently turned off.

## Production Failure Signature

In production, this cluster of bugs produces a characteristic signature:
- Validation loss fluctuates across repeated calls on identical data (dropout active during eval).
- Checkpoint scores depend on the order in which validation batches or test sets were evaluated (running stats mutated).
- Training loss drops abruptly right after the first validation step and then diverges on unseen test data (model stuck in eval mode).

## Complexity and Performance

Saving and restoring `training` flags is O(L) in the number of stateful layers L, which is negligible compared to a single forward pass. Moving the EMA update inside `if self.training:` actually eliminates redundant mean/variance reductions during inference, slightly reducing evaluation latency and memory traffic.

## Prevention

1. Always wrap evaluation and inference blocks in a context manager (`with eval_mode(model):`) that snapshots per-layer flags and restores them inside `finally:` so exceptions cannot leave a model in the wrong mode.
2. Write unit tests that call `evaluate()` from `train()` mode with nonzero dropout and assert exact determinism.
3. Add a regression test asserting that `running_mean` and `running_var` are bitwise unchanged after an eval-mode forward pass on a distribution-shifted batch.
