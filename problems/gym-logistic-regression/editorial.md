# Editorial: Logistic Regression (Stable BCE)

Binary logistic regression models `P(y = 1 | x) = σ(z)` with logit `z = xᵀ w + b` and `σ(z) = 1 / (1 + exp(-z))`. Computing probabilities first and then calling `log(p)` overflows or produces `NaN` gradients on extreme logits, so production code works directly in logit space.

## Core Math and Intuition

For label `y ∈ {0, 1}` and logit `z`, binary cross-entropy (BCE) simplifies to:

```text
-y · log σ(z) - (1 - y) · log(1 - σ(z))
  = max(z, 0) - z · y + log(1 + exp(-|z|))
```

Because `-|z| ≤ 0`, `exp(-|z|)` stays in `(0, 1]` and never overflows. Using `np.log1p` keeps full precision when `|z|` is large. Adding L2 regularization `(λ / (2N)) · ||w||²` (excluding bias `b`, so class priors are not shrunk) yields:

```text
∇_w L = (1 / N) · Xᵀ (σ(z) - y) + (λ / N) · w
∂L/∂b = (1 / N) · Σ (σ(z_i) - y_i)
```

## Solution Walkthrough

- `sigmoid(z)` branches on sign in `float64`: for `x >= 0`, it returns `1 / (1 + exp(-x))`; for `x < 0`, it computes `ez = exp(x)` and returns `ez / (1 + ez)`. At `±1000`, `exp(-1000)` underflows cleanly to `0.0` with no warnings, returning exact `0.0` and `1.0`. The alternative `0.5 * (1 + tanh(0.5 * x))` is equally stable.
- `bce_loss(logits, y, w=None, l2=0.0)` averages `np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))`, adding `(l2 / (2 * N)) * sum(w * w)` only when `w is not None` and `l2 > 0`. The alternative uses `np.logaddexp(0.0, z) - yt * z`, which is mathematically identical.
- `fit_logistic` initializes `w = np.zeros(D)`, `b = 0.0`, and runs `steps` iterations of batch gradient descent using `diff = sigmoid(X @ w + b) - yt`.

## Complexity

Each training step costs `O(N · D)` time and `O(N + D)` working memory (`O(steps · N · D)` total). `sigmoid` and `bce_loss` run in `O(N)` time (plus `O(D)` when `w` is passed).

## Edge Cases and Pitfalls

- **Extreme logits:** Naive `1 / (1 + exp(-z))` warns at `-1000`, and `-y * log(p)` creates `0.0 * (-inf) = NaN`.
- **Regularizing bias:** Penalizing `b` drags predictions toward `0.5` on imbalanced data.
- **Guard on `w`:** Check `w is not None and l2 > 0.0` before indexing or squaring `w`.

## Production Lessons

Frameworks fuse sigmoid and cross-entropy in logit space (`BCEWithLogitsLoss`) for stability and speed. In practice, standardize features and use L-BFGS or Newton-Raphson when `N` and `D` fit in memory to exploit quadratic convergence near the unique minimum.
