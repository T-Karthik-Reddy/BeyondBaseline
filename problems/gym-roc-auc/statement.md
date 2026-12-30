# ROC AUC & Average Precision with Ties

Implement two ranking metrics using **NumPy** only.

## `roc_auc(y_true, scores)`
The probability that a random positive scores higher than a random negative. A tie counts as half:
```text
AUC = P(s⁺ > s⁻) + 0.5 · P(s⁺ = s⁻)
```

## `average_precision(y_true, scores)`
Go through the **distinct** score values from high to low. At each one, predict positive for every row with that score or higher:
```text
AP = Σ (Rₙ − Rₙ₋₁) · Pₙ        with R₀ = 0
```

## Rules
- `y_true` holds `0` and `1`; `scores` holds floats. Both have shape `(n,)`. Return a Python float.
- Rows with the same score move together. Shuffling the rows must not change either result.
- Raise `ValueError` if `roc_auc` gets only one class, or if `average_precision` gets no positives.
- Your code must handle 40,000 rows. Comparing every positive with every negative needs too much memory.
