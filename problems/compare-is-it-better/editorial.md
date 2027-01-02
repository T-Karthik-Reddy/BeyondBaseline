# Editorial: Is It Really Better, or Just Lucky?

## Core Intuition
Testing six candidate models on the same 1,500 evaluation rows creates two classic statistical traps: **ignoring paired structure** and **ignoring multiple comparisons**.

On a shared test set, models agree on almost every easy example. Only the **discordant pairs** — rows where only A is right (`only_a`) or only B is right (`only_b`) — contain information about which model is better. Comparing two independent confidence intervals discards that correlation and inflates variance, hiding real improvements. Similarly, checking six candidates at `alpha = 0.05` each raises the family-wise false-positive rate (probability that at least one null candidate looks significant by chance) to `1 - 0.95^6 ≈ 26.5%`.

## Exact Solution Walkthrough
1. **`paired_bootstrap(y, pred_a, pred_b, n_boot, rng)`:** Compute `diff = (pred_b == y).astype(int) - (pred_a == y).astype(int)` in `{-1, 0, +1}`. Resample `n` indices with replacement once per draw and average `diff` on those shared indices, returning `(diff.mean(), p2.5, p97.5)`. The alternative (`solutions/alternative/significance.py`) runs in `O(n_boot)` regardless of `n` by sampling `(wins, losses, ties)` from a `Multinomial`.
2. **`mcnemar_p(y, pred_a, pred_b)`:** Under the null, each discordant row is a fair coin flip (`p = 0.5`). With `n = only_a + only_b` and `s = min(only_a, only_b)`, return `1.0` if `n == 0`; else compute `min(1.0, 2 × sum_{k=0..s} C(n, k) / 2^n)`. `math.comb` works for moderate `n`, while the alternative uses `math.lgamma` + log-sum-exp to handle thousands of discordant rows without overflow.
3. **`holm(p_values)`:** Sort the `m` p-values ascending, multiply rank `r` by `(m - r)`, enforce cumulative monotonicity (`highest = max(highest, min(1.0, (m - r) * p[i]))`), and restore original order. Holm controls family-wise error at `alpha` while beating Bonferroni (`m × p`) in power.
4. **`compare_to_baseline(...)`:** Adjust McNemar p-values with `holm`, compute 2,000-resample paired bootstrap CIs, set `verdict` to `"better"`/`"worse"` if `p < alpha` (else `"unclear"`), and pick the best `"better"` model with `gain >= min_gain` (`0.01`), or `"baseline"`.

## Tradeoffs & Dataset Results
Exact binomial McNemar avoids chi-squared continuity bias for small `n`. On this dataset:
- `wide`: significant and `>= min_gain` — ship it.
- `seeded`: raw `p < 0.05`, `"unclear"` after Holm — lucky noise.
- `patched`: significant, but gain `< 0.01` — too small to justify rollout.
- `pruned`: significantly `"worse"`.

## Edge Cases & Failure Modes
- **Overflow in `2**n`:** Dividing bigints `tail / 2**n` as floats throws `OverflowError` for `n >= 1024`; log-space `lgamma` fixes it.
- **Zero discordant rows:** Return `1.0` when `n == 0` instead of dividing by zero.
- **Missing monotonicity:** Skipping the running max in Holm breaks step-down validity.

## Production Lessons
Significance tells you whether a gain is real; `min_gain` tells you whether it matters. Use paired intervals, adjust for multiple candidates, and require both gates before replacing production models.
