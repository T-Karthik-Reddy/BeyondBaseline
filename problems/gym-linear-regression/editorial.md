# Editorial: Vectorized Gradient Descent

For design matrix `X` of shape `(N, D)` and targets `y` of shape `(N,)`:
```text
y_hat = X @ w + b
e     = y_hat - y
L     = (1 / N) · ||e||²
```
Taking partial derivatives yields:
```text
∇_w L = (2 / N) · (Xᵀ @ e)
∂L/∂b = (2 / N) · Σ e_i
```
Vectorizing with `X.T @ err` avoids Python loops and matches the analytical Hessian condition number directly.
