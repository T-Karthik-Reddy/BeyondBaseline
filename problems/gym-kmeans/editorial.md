# Editorial: Gradient Boosting from Stumps

Gradient boosting builds an additive ensemble of weak learners sequentially, where each new learner fits the negative gradient of the loss with respect to the current predictions. For squared-error regression `L(y, F) = 0.5 · (y - F)²`, the negative gradient is simply the residual `r = y - F(X)`.

## Core Intuition & Math

Consider a single regression stump splitting `n` targets `r` into left `(n_L, S_L)` and right `(n_R, S_R)` where `S_L` and `S_R` are the target sums and `n_L + n_R = n`. Predicting each side's mean `μ_L = S_L / n_L` and `μ_R = S_R / n_R` yields total squared error:

```text
SSE = Σ_{i in L} (r_i - μ_L)² + Σ_{i in R} (r_i - μ_R)²
    = Σ r_i² - (S_L² / n_L + S_R² / n_R)
```

Because `Σ r_i²` is constant across all candidate splits, minimizing `SSE` is equivalent to **maximizing** the gain `S_L² / n_L + S_R² / n_R`. With centered residuals (`r - r.mean()`), `S_R = -S_L`, simplifying gain further to `S_L² · n / (n_L · n_R)`.

## Solution Walkthrough

1. **`fit_stump(X, r)`**: Sort each feature column once with `kind="stable"`, compute prefix sums `np.cumsum`, mask out illegal splits where `x[:-1] == x[1:]` with `-np.inf`, and take `argmax`. Return `(feature, midpoint, left_mean, right_mean)`, or `(0, inf, mean, mean)` if all features are constant.
2. **`fit_boosting(X, y, n_rounds, lr)`**: Initialize `current` to `mean(y)`. In each round, fit a stump to `y - current` and update `current += lr * apply(stump, X)`.
3. **`predict(model, X)`**: Start from `base = mean(y)` and add `lr * apply(stump, X)` for every stored stump.

The **alternative solution** factors out `_Splitter(X)`, sorting all `d` columns **once before boosting begins** and reusing `self.order`, `self.x`, and `self.allowed` in every round.

## Complexity

Let `n` be rows, `d` features, and `R` rounds. Re-sorting each round takes `O(R · d · n log n)`; pre-sorting in `_Splitter` reduces total training time to `O(d · n log n + R · d · n)` with `O(d · n)` memory. Prediction runs in `O(R · n)`.

## Edge Cases & Pitfalls

- **Splitting equal feature values:** Cutting between two identical values cannot actually separate them under `<=`, corrupting the gain comparison. Guard with `x[:-1] < x[1:]`.
- **Tie-breaking:** Lower feature index, then smaller threshold. `np.argmax` returns the first maximum index, and strict `>` when comparing features preserves the earliest winner.
- **Forgetting `lr` at inference:** Either store `lr` separately and multiply during `predict`, or pre-multiply leaf values when storing trees.
- **Fitting `y` instead of residuals:** Every round then fits the exact same stump.

## Production Lessons

XGBoost and LightGBM extend this exact template by adding second-order Hessian weights (`g_i, h_i`), L2 leaf regularization (`S_L² / (n_L + λ)`), histogram binning over quantiles to reduce threshold checks from `n` to ~256, and deeper trees to capture feature interactions.
