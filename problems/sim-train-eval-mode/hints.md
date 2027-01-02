## Hint 1: Conceptual
Training mode and evaluation mode change layer semantics in two distinct ways: stochastic regularization (Dropout) turns off, and normalization layers (BatchNorm) switch from live batch statistics to frozen running statistics.

## Hint 2: Diagnostic
Test each boundary independently:
1. Call `evaluate()` while `model` starts in `train()` mode with `dropout_rate > 0` and verify repeated calls agree.
2. Put `model` in `eval()` mode, snapshot `running_mean` and `running_var`, pass a shifted batch through `forward()`, and compare against the snapshot.
3. Enter and exit `with eval_mode(model):` from `train()` mode and verify every layer's `training` flag is restored.

## Hint 3: Implementation
- In `evaluator.py`, snapshot `model.training` and `[layer.training for layer in model.layers()]`, call `model.eval()`, and restore in a `finally` block.
- In `layers.py`, move the exponential moving average updates inside the `if self.training:` branch.
- In `trainer.py`, snapshot prior flags before calling `model.eval()` and restore them inside `finally:`.
