# Editorial: Vectorized Linear Regression with Gradient Descent

Linear regression minimizes mean squared error (MSE) over a design matrix `X` of shape `(N, D)` and targets `y` of shape `(N,)`. Because the objective is a convex quadratic in `(w, b)`, every stationary point is globally optimal.

## Core Math and Intuition

With predictions `y_hat = X @ w + b` and residuals `e = y_hat - y`:

```text
L(w, b) = (1 / N) · ||e||² = (1 / N) · Σ (x_iᵀ w + b - y_i)²
∇_w L   = (2 / N) · (Xᵀ @ e)
∂L/∂b   = (2 / N) · Σ e_i
```

The `2 / N` factor comes from differentiating the square and the mean; omitting `2` halves the effective learning rate and breaks step-by-step `loss_history` checks. The Hessian with respect to `w` is `H = (2 / N) · Xᵀ X`, whose largest eigenvalue `λ_max` governs stability: full-batch gradient descent decreases monotonically only when `lr < 2 / λ_max`.

## Solution Walkthrough

The reference solution casts `X`, `y`, and `w` to `float64` to prevent integer truncation and float32 drift.

- `mse_loss` computes `err = X @ w + float(b) - y` and returns `float(np.mean(err * err))`. The alternative uses `np.dot(diff, diff) / diff.shape[0]`, avoiding a temporary squared array.
- `compute_gradients` computes `dw = (2.0 / n) * (X.T @ err)` and `db = float((2.0 / n) * np.sum(err))`. The alternative broadcasts `X * residuals[:, None]` before averaging along axis `0`, allocating an extra `(N, D)` intermediate array.
- `fit_linear_regression` initializes `w = np.zeros(D)` and `b = 0.0`, then runs `steps` iterations: record `mse_loss` *before* updating so `loss_history` has length `steps` starting at the zero-weight baseline, compute `(dw, db)`, and update `w` and `b`.

## Complexity

Each iteration runs in `O(N · D)` time, giving `O(steps · N · D)` total time. Working memory is `O(N + D)` beyond `X`, plus `O(steps)` for `loss_history`.

## Edge Cases and Pitfalls

- **In-place mutation:** `w -= lr * dw` is safe only on the locally allocated `w` inside `fit_linear_regression`; never mutate caller arrays in helper functions.
- **Unscaled features:** Wide scale gaps across columns inflate the Hessian condition number `κ = λ_max / λ_min`, causing `lr = 0.05` to diverge without standardization.
- **Logging order:** Recording loss after the update shifts `loss_history` by one step and hides the initial baseline loss.

## Production Lessons

Batch gradient descent is clear and exact, but production pipelines standardize features first, stop on gradient norm or relative loss tolerance, and prefer L-BFGS/Adam for ill-conditioned problems or QR/SVD solvers (`lstsq`) when `D` is small enough for closed-form solutions.
