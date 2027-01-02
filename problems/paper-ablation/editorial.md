# Editorial: Why Ablations Need Paired Seeds and Pairwise Checks

## What the Leave-One-Out Study Reveals

Testing the paper's claim—"all five parts are essential"—with `leave_one_out` immediately breaks the story into three distinct findings:

- **`hidden` and `scale` are genuinely needed.** Removing either drops accuracy by more than 20 points, with the entire 95% confidence interval well above zero.
- **`smooth` has zero effect.** The model predicts using the sign of its linear output; shrinking every training target by 10% scales the learned weights uniformly without flipping any prediction sign.
- **`ridge` and `noise` both look slightly harmful.** Dropping either alone raises accuracy by roughly one to two points.

That last result is the classic ablation trap. Taking the leave-one-out table at face value tempts you to remove both `ridge` and `noise`—which would drop accuracy by about 14 points.

## Why Redundant Pairs Fool One-at-a-Time Tests

`ridge` and `noise` solve the same problem: preventing 90 hidden units from memorizing 110 training rows. Adding Gaussian noise to inputs during linear training is mathematically equivalent to Tikhonov (L2) weight regularization, as Chris Bishop showed in 1995. When both are active, the model is slightly over-regularized, so dropping either alone helps. When both are removed, nothing constrains the weights and overfitting dominates.

The `backups` function measures this interaction directly for each seed:

```text
extra = cost(remove a and b) - cost(remove a) - cost(remove b)
      = score(-a) + score(-b) - score(full) - score(-a, -b)
```

For an additive pair, `extra` centers near zero. For redundant backups, removing both hurts far more than the sum of removing each alone, pushing the entire confidence interval above `min_extra`.

## Solution Walkthrough and Complexity

- **`paired_interval`:** Computes sample mean, sample standard deviation (`ddof=1`), and half-width `t95(n - 1) * sd / sqrt(n)`. Pairing by seed subtracts out per-dataset difficulty before computing variance, dramatically tightening intervals.
- **Memoization (`_scorer`):** Caches `tuple(kept) -> scores` across seeds so repeated queries (such as `without()` and `without(a)` inside `backups` and `smallest_version`) never retrain the same subset and seed twice.
- **`smallest_version`:** Iterates subsets in ascending cardinality (`0..len(parts)`) and returns the smallest subset with mean cost `<= max_cost` (breaking ties by lowest mean cost). That finds the minimal three-part recipe: `hidden`, `scale`, and `ridge`.

Computing all subsets costs `O(2^k · S)` training runs for `k` parts and `S` seeds; leave-one-out is `O(k · S)`, and pairwise backup checks are `O(k^2 · S)`.

## Edge Cases and Production Lessons

- **Multiple-comparison bias:** Searching `2^5 = 32` subsets and picking the best makes its score slightly optimistic. Always confirm the winning minimal configuration on fresh held-out seeds.
- **Real-world scaling:** When `k` is large, exhaustive search is intractable—use leave-one-out first, then selectively test pairs of components that share a mechanistic role (for example, dropout plus weight decay, or two augmentation families).
