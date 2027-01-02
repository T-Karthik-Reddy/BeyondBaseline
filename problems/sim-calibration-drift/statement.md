# The Overconfident Thermometer

A post-hoc probability calibration module passes its smoke test at `T = 1.0`, yet behaves dangerously when deployed on real classifiers:

- Increasing `T` above `1.0` to soften overconfident logits makes predicted probabilities *more* extreme instead of softer.
- Passing `T = 0.0` or negative temperatures silently succeeds and inverts class probabilities.
- Reported Expected Calibration Error (ECE) looks artificially low whenever the model emits `p = 1.0` on wrong examples.

## Your Repository

- `scaling.py` — `apply_temperature(logits, temperature)` rescales raw logits.
- `validator.py` — `validate_temperature(temperature)` checks temperature validity.
- `ece.py` — `expected_calibration_error(probs, labels, n_bins)` computes binned calibration error.
- `calibrator.py` — `calibrate_and_evaluate(logits, labels, temperature, n_bins)` runs the full calibration pipeline.
- `test_diagnosis.py` — currently runs a smoke test at `T = 1.0` with interior probabilities.

## Your Task

1. Identify the **three real bugs** (and ignore the two distractors in `diagnosis_items`).
2. Add assertions to `run_diagnosis()` in `test_diagnosis.py` that pass on the fixed repo and fail on each single-bug mutant.
3. Patch `scaling.py`, `validator.py`, and `ece.py` so logits are divided by `T`, invalid `T` values raise `ValueError`, and ECE includes `p == 1.0` in the highest bin.
