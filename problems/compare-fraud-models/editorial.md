# Editorial: Which Fraud Model Should Ship?

## Core Intuition
Offline model selection fails silently in three predictable ways: **entity leakage across folds**, **preprocessing leakage before splitting**, and **optimizing a metric decoupled from serving constraints**. A fraud dataset where ~80% of transactions are legitimate makes raw accuracy useless — a constant "never flag" classifier scores 80% accuracy with zero recall. Average precision (AP) measures ranking quality across thresholds and focuses directly on the rare positive class.

Meanwhile, multiple transactions from the same user share merchant habits, device fingerprints, and spend ranges. If a plain random split places one user's payments in both train and test, flexible models memorize user signatures rather than generalizable fraud patterns, unfairly favoring higher-capacity models and distorting the leaderboard.

## Exact Solution Walkthrough
1. **`make_folds(users, n_folds, seed)`:** Permute `np.unique(users)` with `np.random.default_rng(seed)` and split via `np.array_split` into `n_folds` balanced groups. Each fold puts rows matching a group in `test` (`np.flatnonzero(in_test)`) and the rest in `train`, keeping every user's rows together.
2. **`compare(makers, X, y, folds)`:** Per fold, compute `mean`/`std` strictly on `X[train]` (clamping zero `std` to `1.0`). Instantiate a fresh model via `make()`, fit on scaled `X[train]`, score scaled `X[test]` with `average_precision`, and track max `ops`/`size_kb` across folds without mutating `X`. Report `mean` and sample `std` (`ddof=1`).
3. **`choose(rows, max_ops, max_size_kb, tolerance)`:** Filter inclusively to `ops <= max_ops` and `size_kb <= max_size_kb` (return `None` if empty). Keep models within `best - tolerance` of the top `mean`, then pick lowest `ops` (ties broken by highest `mean`).

The alternative (`solutions/alternative/compare.py`) deals shuffled users round-robin and precomputes standardized folds once, passing `.copy()` to guard against mutation.

## Tradeoffs & Complexity
Fold creation is `O(N log N)`. Comparing `M` models over `K` folds costs `O(M × K)` fits. A pre-registered `tolerance` (e.g., `0.01` AP) treats differences inside cross-fold noise as ties, favoring fewer ops. Here `large-boosting` scores highest AP but needs `400` ops (over the `150` budget), so `small-boosting` ships.

## Edge Cases & Failure Modes
- **Constant features:** Dividing by `std = 0` yields `NaN`; replacing `0` with `1.0` keeps centered values at `0.0`.
- **Scaling before splitting:** Global mean/std leaks test statistics into training.
- **Post-hoc tolerance:** Tuning `tolerance` after seeing results rationalizes a favorite.
- **Reusing instances:** Failing to call `make()` per fold leaks weights across folds.

## Production Lessons
Group splits by entity (user, account, device), fit transforms strictly inside each fold, log worst-case ops/size alongside AP, and lock tolerances before running experiments.
