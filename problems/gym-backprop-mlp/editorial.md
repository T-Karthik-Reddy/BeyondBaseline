# Editorial: Backpropagation with Gradient Checks

Writing backpropagation for a 2-layer MLP (`Linear → tanh → Linear → MSE`) is an exercise in tracking **shapes**, **reduction factors**, and **cached intermediates**. Once those three align, the reverse pass mirrors the forward graph line by line.

## Core Math: Matrix-Form Chain Rule

In the forward pass:
```text
z1    = X @ W1 + b1       # (N, H)
h1    = tanh(z1)          # (N, H)
y_hat = h1 @ W2 + b2      # (N, O)
loss  = mean((y_hat - y)²)
```
Here `y.size = N * O` is the total number of elements averaged by `np.mean`. Differentiating `loss` with respect to `y_hat` gives the upstream seed gradient:
```text
dy_hat = (2 / (N * O)) * (y_hat - y)   # (N, O)
```
From there, the chain rule propagates backward through each primitive:
- **Second linear layer:** `dW2 = h1.T @ dy_hat` (`(H, O)`), `db2 = sum(dy_hat, axis=0)` (`(O,)`), and `dh1 = dy_hat @ W2.T` (`(N, H)`).
- **`tanh` nonlinearity:** Because the derivative of `tanh(z)` is `1 - tanh²(z)` (equivalently `sech²(z) = 1 / cosh²(z)`), reuse the cached `h1` to compute `dz1 = dh1 * (1 - h1 * h1)`.
- **First linear layer:** `dW1 = X.T @ dz1` (`(D, H)`) and `db1 = sum(dz1, axis=0)` (`(H,)`).

## Exact Solution Walkthrough and Numerical Choice

`reference.py` casts all inputs to `float64` in `forward`, `mse_loss`, and `backward`, caching `X`, `W2`, and `h1` so `backward` computes `1.0 - h1 * h1` without extra transcendental calls. By contrast, `alternative.py` uses `1.0 / (np.cosh(cache["z"]) ** 2)`. Both are mathematically identical, **but `1 - h1 * h1` is strictly safer numerically**: for `|z| > 710` in `float64`, `np.cosh(z)` overflows to `inf` (though `1 / inf²` yields `0.0`, intermediate overflow triggers floating-point warnings and produces `NaN` in less forgiving expressions). Caching `h1` is also faster because it avoids recomputing `tanh` or `cosh`.

## Complexity, Edge Cases, and Failure Modes

Forward and backward passes share the same asymptotic cost: `O(N * D * H + N * H * O)` FLOPs, dominated by the matrix multiplies. Classic implementation bugs include:
- **Wrong reduction factor:** Dividing by `N` instead of `y.size = N * O` silently scales every gradient by `O` when `O > 1`.
- **Missing factor of `2`:** Dropping `2.0` from the MSE derivative leaves gradients half as large—a bug that training loss curves can hide, yet finite-difference checks catch immediately.
- **Bias shape errors:** Forgetting `axis=0` collapses `db` to a scalar, or keeping `keepdims=True` produces `(1, O)` instead of `(O,)`.

## Production Lessons

Always validate custom backward passes with **central finite differences**, `(f(θ + ε) - f(θ - ε)) / (2ε)`, in `float64` (`ε = 1e-6`). Central differences cancel the first-order truncation error, yielding `O(ε²)` accuracy compared with `O(ε)` for one-sided differences, and immediately pinpoint sign errors, missing factors, or broken activation derivatives before any training run begins.
