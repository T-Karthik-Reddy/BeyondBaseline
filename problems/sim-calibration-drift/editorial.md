# Editorial: The Overconfident Thermometer

## Root Causes

Three subtle bugs corrupt both probability calibration and the metric meant to measure it:

1. **Multiplication instead of division (`scaling.py`)**: `apply_temperature` returned `arr * temperature` instead of `arr / temperature`. At the identity smoke test `T = 1.0`, multiplication and division agree completely, hiding the bug. For any `T > 1.0`, multiplying amplifies logit magnitude and makes an overconfident model even sharper.
2. **Missing positivity check (`validator.py`)**: `validate_temperature` returned `float(temperature)` unchecked. Zero causes division-by-zero (`inf`/`nan`), negative `T` negates logits and inverts the model's ranking, and `NaN` silently propagates through downstream scoring.
3. **Half-open final ECE bin (`ece.py`)**: Every bin used `(p >= low) & (p < high)`. Because `edges[-1] == 1.0`, saturated predictions with `p == 1.0` never matched any bin and were dropped from the ECE numerator while still remaining in `n = len(p)` in the denominator. That systematically rewards overconfident wrong predictions with an artificially tiny ECE.

## Mathematical Intuition

Temperature scaling maps raw logits `z` to calibrated probabilities via `p = sigmoid(z / T)` (or `softmax(z / T)` for multiclass) for `T > 0`:

- As `T -> infinity`, `z / T -> 0` and `p -> 0.5` (maximum entropy / complete softening).
- As `T -> 0+`, `|z / T| -> infinity` and `p -> {0, 1}` (hard argmax).
- Requiring `T > 0` and finite guarantees strict monotonicity of `sigmoid(z / T)`, preserving ranking (ROC AUC) exactly while adjusting confidence.

Expected Calibration Error partitions `[0, 1]` into `M` bins `B_1, ..., B_M` and computes:

`ECE = sum_{m=1..M} (|B_m| / N) * |acc(B_m) - conf(B_m)|`

Because `[0, 1]` is closed on the right, bins `1..M-1` are half-open `[a, b)` and the final bin `M` must be closed `[a, 1.0]` so that `sum_m |B_m| = N` holds for every valid probability vector.

## Production Failure Signature

In production monitoring, these defects look like:

- Calibration optimization pushes `T` toward `0.5` (inversely compensating for `z * T`) or diverges to `inf`/`nan`.
- Sudden class inversions after an automated recalibration run accepts a negative `T`.
- ECE drops mysteriously toward zero as logits saturate, even while Brier score and log-loss spike on `p == 1.0` errors.

## Complexity

Scaling logits and evaluating sigmoid are `O(N)` time and space. Binned ECE loops over `M` bins over `N` predictions in `O(M * N)` time (or `O(N)` via `np.digitize` / integer bucket indexing). Validation is `O(1)`.

## Prevention

- Never test temperature scaling solely at `T = 1.0`; always test `T = 2.0` (softening) and `T = 0.5` (sharpening).
- Add explicit boundary tests for `T <= 0`, `NaN`, and `inf` expecting `ValueError`.
- Assert the bin-coverage invariant `sum(count_per_bin) == len(probs)` inside ECE unit tests, and always include `p = 0.0` and `p = 1.0` edge cases.
- Pair ECE with a strictly proper scoring rule like log-loss or Brier score, which cannot be gamed by binning boundaries.
