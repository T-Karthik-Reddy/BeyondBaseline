# Editorial: Calibration Metrics (Brier Score & ECE)

## Intuition & Math

Ranking metrics like ROC-AUC only verify whether positives outrank negatives. When downstream systems treat outputs as probabilities—for bidding, triage thresholds, or ensembling—predictions must be **calibrated**: items scored near `0.8` should be positive roughly `80%` of the time.

- **Brier Score**: `Brier = (1 / N) × ∑ᵢ (pᵢ − yᵢ)²`, a strictly proper scoring rule capturing both calibration and sharpness. Squaring penalizes confident mistakes heavily. A constant predictor outputting the base rate achieves `r × (1 − r)`, so compare Brier against a baseline or competing models on the same dataset.
- **Expected Calibration Error (ECE)**: Partition `[0, 1]` into `B` equal-width bins `I₁, …, I_B`, then sum the sample-weighted gap between average confidence and empirical accuracy across non-empty bins: `ECE = ∑_b (|I_b| / N) × |conf(I_b) − acc(I_b)|`.

## Algorithm Walkthrough

The reference converts `y_true` and `y_prob` to `float64` via `np.asarray`, avoiding integer truncation or `float32` accumulation drift, and computes Brier with `np.mean((p - y) ** 2)`.

For ECE, `np.linspace(0.0, 1.0, n_bins + 1)` builds the bin edges. Each bin masks:

```python
mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
```

Half-open intervals assign boundary values like `0.2` to exactly one bin, while closing the last bin on the right captures `p == 1.0`. Guarding with `if np.any(mask)` prevents dividing by zero on empty bins. Each non-empty bin adds `(np.sum(mask) / n) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))`.

## Complexity

For `N` predictions and `B = n_bins`:
- **Time**: `O(B × N)` due to one scan per bin (`np.digitize` + `np.bincount` lowers this to `O(N + B)`).
- **Space**: `O(N)` for the `float64` arrays and boolean mask.

## Edge Cases & Pitfalls

- **Exact `1.0` probabilities**: Using `p < hi` on the last bin silently drops perfect-confidence samples and underestimates ECE.
- **Empty bins**: Calling `np.mean` on an empty slice emits `RuntimeWarning` and turns ECE into `NaN`.
- **Bin count trade-off**: Too few bins allow opposing miscalibration errors to cancel; too many produce noisy small-sample estimates.

## Production Lessons

Fixed-width ECE struggles on skewed scores: if `95%` of predictions fall in `[0.0, 0.1]`, one bin dominates. Pair Brier and fixed-width ECE with equal-mass (adaptive) ECE, reliability diagrams, and class-wise checks after post-hoc calibration (Platt scaling or isotonic regression).
