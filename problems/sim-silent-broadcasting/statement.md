# Silent NumPy Broadcasting & Shape Collapse

A NumPy residual MLP module passes basic smoke checks on uniform positive inputs, yet real batches exhibit wildly incorrect losses, sample-to-sample leakage inside LayerNorm, and corrupted skip connections.

## Your Mission

Audit the 4-file codebase (`layers.py`, `losses.py`, `model.py`, `test_diagnosis.py`) and fix all 3 silent tensor bugs.

### 1. Diagnosis — `test_diagnosis.py`
Implement `run_diagnosis()` in `test_diagnosis.py`:
- Must **pass** on the clean reference implementation.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `broadcast-residual` (`losses.py`): `(N,) - (N, 1)` silently broadcasts to `(N, N)` instead of computing elementwise loss.
  2. `wrong-norm-axis` (`layers.py`): LayerNorm normalizes across batch axis `0` instead of feature axis `-1`.
  3. `aliased-update` (`model.py`): In-place mutation (`h = x; h[h < 0] = 0`) corrupts the skip tensor and caller input.

### 2. Patch — Fix All 3 Modules
- **`layers.py`**: Normalize strictly along `axis=-1` (`keepdims=True`) so every sample is normalized independently across its features.
- **`losses.py`**: Validate and align `preds` and `targets` to matching `(N,)` vectors before subtracting, returning scalar MSE and a gradient with `grad.shape == np.asarray(preds).shape`.
- **`model.py`**: Copy/isolate the skip path (`skip = np.array(x, dtype=np.float64, copy=True)`) and never mutate `x` or `skip` in place.
