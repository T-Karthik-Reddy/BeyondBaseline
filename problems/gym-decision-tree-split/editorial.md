# Editorial: Decision Tree Best Split (Gini)

A CART classification tree partitions the feature space recursively using axis-aligned splits `X[:, j] <= threshold`. At each node, it greedily chooses the feature and threshold that produce the cleanest child class distributions as measured by weighted Gini impurity reduction.

## Core Intuition & Math

Gini impurity is the probability of misclassifying a randomly chosen sample from a node if you assign it a random label drawn from the node's own class frequencies:

```text
G(S) = 1 - Σ_c p_c²
```

It equals `0` for an empty or pure node and peaks at `1 - 1/K` for `K` equally balanced classes. Evaluating a split into left child `L` (`n_left` samples) and right child `R` (`n_right` samples) gives the weighted Gini gain:

```text
gain = G(S) - (n_left / n) · G(L) - (n_right / n) · G(R)
```

For continuous features, checking arbitrary thresholds is unnecessary because class assignments only change between distinct sorted values. Testing **midpoints** `0.5 · (v_i + v_{i+1})` between consecutive unique values maximizes the margin between adjacent training samples and ensures both children are non-empty.

## Solution Walkthrough

1. **`gini_impurity(y)`**: Return `0.0` if `y` is empty. Otherwise count class occurrences via `np.unique(..., return_counts=True)` (works for any label dtype, including negative or non-contiguous labels) or `np.bincount(y)` (faster for non-negative integer labels), divide by `n`, and compute `1.0 - Σ p_c²`.
2. **`find_best_split(X, y)`**: Compute `parent = gini_impurity(y)` and initialize `best = (-1, 0.0, 0.0)`.
   - The **reference solution** takes `uniq = np.unique(X[:, j])`, builds all midpoint thresholds, and masks `col <= thr`.
   - The **alternative solution** sorts column `j` with `np.argsort`, skips adjacent equal values (`vals[i] == vals[i + 1]`), and splits at index `i + 1`.
   - Update only when `gain > best_gain + 1e-12` to ignore floating-point noise on ties.

## Complexity

Let `n` be the number of samples, `d` the number of features, and `U_j <= n` the number of unique values in column `j`. Recomputing `gini_impurity` from scratch for each candidate costs `O(n)` per threshold, giving `O(d · n²)` worst-case time (or `O(d · n log n + d · n²)`) and `O(n)` auxiliary space.

## Edge Cases & Pitfalls

- **Pure nodes and constant features:** Return `(-1, 0.0, 0.0)` when `uniq.size < 2` or no split yields `gain > 1e-12`.
- **Splitting between tied values:** If `vals[i] == vals[i + 1]`, the midpoint equals the tied value, causing `<=` to dump all tied samples into one child and mismatching the intended split count.
- **Label dtype assumptions:** `np.bincount` fails on negative or string labels; `np.unique` is safer unless labels are guaranteed non-negative integers.

## Production Lessons

Scikit-learn and XGBoost avoid `O(n²)` impurity recomputation by sorting once per feature and sweeping a single class-count histogram incrementally, reducing split search to `O(d · n log n)` (or `O(d · n)` with quantile binning).
