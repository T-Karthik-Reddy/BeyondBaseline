## Hint 1
Center `X` and `y` by their column/scalar means first.
## Hint 2
Solve `(X_c.T @ X_c + alpha * np.eye(D)) @ w = X_c.T @ y_c` with `np.linalg.solve`, then recover `b = y_mean - X_mean @ w`.
