# Is It Really Better, or Just Lucky?

Six candidate models were tested on the same 1,500 rows as the model in production. Several score higher. With six tries, one of them was always likely to look good by chance.

Write four functions in `significance.py`. All labels and predictions are integer arrays of the same length.

## 1. `paired_bootstrap(y, pred_a, pred_b, n_boot, rng)`
Return `(gain, low, high)`.

- `gain` is accuracy of B minus accuracy of A on the real data.
- `low` and `high` are the 2.5 and 97.5 percentiles of the gain over `n_boot` resamples.
- Each resample draws `len(y)` rows with replacement, and uses the **same rows for both models**.
- `rng` is a NumPy `Generator`.

## 2. `mcnemar_p(y, pred_a, pred_b)`
Return the exact two-sided McNemar p-value.

- Count the rows where only A is right and the rows where only B is right. Rows where both are right or both are wrong say nothing about the difference.
- If the models are equally good, each of those rows is a fair coin flip. The p-value is twice the chance of a split at least this uneven on the smaller side, and never more than 1.
- With no such rows, return `1.0`. It must also work with thousands of them.

## 3. `holm(p_values)`
Return Holm-adjusted p-values in the original order.

Sort the `m` p-values from smallest to largest, and multiply them by `m`, `m - 1`, ..., `1`. Each adjusted value must be at least as large as the one before it, and at most 1.

## 4. `compare_to_baseline(y, baseline, candidates, rng, alpha=0.05, min_gain=0.01)`
`candidates` maps names to predictions. Return `{"rows": [...], "choice": name}` with one row per candidate, in the same order:

```python
{"model": "wide", "accuracy": 0.87, "gain": 0.03, "low": 0.01, "high": 0.05, "p": 0.001, "verdict": "better"}
```

- Use 2,000 resamples. `p` is the Holm-adjusted McNemar p-value over all candidates.
- `verdict` is `"better"` or `"worse"` if `p < alpha`, depending on the sign of the gain. Otherwise it is `"unclear"`.
- `choice` is the `"better"` candidate with the largest gain, as long as that gain is at least `min_gain`. Otherwise it is `"baseline"`.
