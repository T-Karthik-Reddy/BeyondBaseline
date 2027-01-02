# Editorial: Ridge Regression (Unpenalized Bias)

## Intuition & Derivation

Ordinary least squares minimizes `‖Xw + b − y‖₂²`, which turns singular under collinear features or `D > N`. Ridge regression adds L2 regularization (`α > 0`):

`L(w, b) = ‖Xw + b − y‖₂² + α × ‖w‖₂²`.

The intercept `b` must remain **unpenalized**—shrinking `b` biases predictions whenever the target mean is non-zero. Setting `∂L/∂b = 0` yields `b* = ȳ − x̄ᵀ w`. Substituting `b*` back centers the problem (`X_c = X − x̄`, `y_c = y − ȳ`), removing `b` entirely. Setting `∂L/∂w = 0` gives the normal equations:

`(X_cᵀ X_c + α I) w = X_cᵀ y_c`.

Adding `α I` shifts every eigenvalue of positive semi-definite `X_cᵀ X_c` up by `α`, guaranteeing a **strictly positive definite**, invertible system even under exact collinearity.

## Algorithm Walkthrough

```python
x_mean = X.mean(axis=0)
y_mean = float(y.mean())
Xc = X - x_mean
yc = y - y_mean
d = X.shape[1]
w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ yc)
b = float(y_mean - x_mean @ w)
return w, b
```

The reference computes column means `x_mean` and scalar `y_mean`, centers `X` and `y`, forms the `D × D` regularized Gram matrix, and calls `np.linalg.solve` (LU factorization, not explicit inversion). It then recovers `b` in the original uncentered space.

## Complexity

For `N` samples and `D` features:
- **Time**: `O(N × D²)` for `Xc.T @ Xc` plus `O(D³)` for `np.linalg.solve`.
- **Space**: `O(N × D + D²)` for `Xc` and the Gram matrix.

## Edge Cases & Pitfalls

- **Avoid `np.linalg.inv(A) @ rhs`**: Explicit inversion is slower and less accurate than `np.linalg.solve(A, rhs)`.
- **Appending a ones column**: Penalizing that extra column shrinks `b` and breaks shift invariance (`y + c` no longer shifts `b` by `c`).
- **Squared condition number**: Forming `Xc.T @ Xc` squares `κ(Xc)`. For extreme ill-conditioning and tiny `α`, SVD or QR on an augmented matrix is more stable.

## Production Lessons

Standardize features before fitting so L2 penalizes coordinates fairly regardless of units. When `D >> N`, use the dual/kernel trick to invert an `N × N` matrix instead of `D × D`, and tune `α` via cross-validation or closed-form GCV error from the SVD of `X_c`.
