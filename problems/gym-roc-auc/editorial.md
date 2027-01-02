# Editorial: ROC AUC & Average Precision with Ties

ROC AUC and Average Precision (AP) evaluate how well scores rank positives above negatives across thresholds. Rows sharing the exact same score must move as one indivisible group; breaking ties by row order silently corrupts results.

## Core Math and Intuition

**ROC AUC** is the probability that a random positive outranks a random negative, crediting ties half:

```text
AUC = P(s⁺ > s⁻) + 0.5 · P(s⁺ = s⁻)
```

Grouping rows by distinct score in ascending order (`pos[g]`, `neg[g]`), each positive in group `g` beats all negatives in lower groups (`neg_below[g]`) and ties all negatives in its own group (`0.5 * neg[g]`). Summing `pos[g] * (neg_below[g] + 0.5 * neg[g])` and dividing by `P · N` yields the exact Mann-Whitney U statistic.

**Average Precision** sweeps *distinct* score thresholds from high to low. At each threshold group, predicting positive for that score or higher gives recall `R_n = TP_n / P` and precision `P_n = TP_n / predicted_n`:

```text
AP = Σ (R_n - R_{n-1}) · P_n    with R_0 = 0
```

Since `R_n - R_{n-1} = pos_rev[n] / P`, AP is the recall-weighted mean precision across unique thresholds.

## Solution Walkthrough

- `_counts(y_true, scores)` casts labels to `int64` and scores to `float64`, groups identical scores in ascending order via `np.unique(scores, return_inverse=True)`, and counts totals and positives with `np.bincount`.
- `roc_auc` raises `ValueError` if either class is absent, computes `neg_below = np.cumsum(neg) - neg`, and divides total wins by `float(pos.sum()) * float(neg.sum())` to prevent integer overflow.
- `average_precision` raises `ValueError` if no positives exist, reverses counts (`[::-1]`), computes cumulative `tp` and `predicted`, and sums `pos_rev / P * tp / predicted`.

The alternative computes ROC AUC as the trapezoidal area under `(FPR, TPR)` points at unique thresholds, and AP with a Python loop flushing only when the next score changes.

## Complexity

Sorting in `np.unique` dominates at `O(n log n)` time and `O(n)` memory. Pairwise comparison takes `O(P · N)` time and memory, which explodes at `n = 40,000`.

## Edge Cases and Pitfalls

- **Row-order dependence:** Stepping through tied scores one row at a time makes metrics depend on file order; grouping ties guarantees permutation invariance.
- **Single-class inputs:** AUC needs both classes and AP needs at least one positive; raise `ValueError` otherwise.
- **Integer overflow:** Cast `pos.sum()` and `neg.sum()` to `float64` before multiplying.

## Production Lessons

Under severe class imbalance, ROC AUC stays high because huge negative counts suppress FPR. A random model scores `0.5` on AUC but only `P / n` (positive prevalence) on AP—always report AP against that prevalence baseline.
