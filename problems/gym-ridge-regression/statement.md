# Ridge Regression (Unpenalized Bias)

Implement `fit_ridge(X, y, alpha)` returning `(w, b)` for Ridge regression minimizing:

`||Xw + b - y||² + alpha * ||w||²`

Requirements:
- Do **not** penalize the intercept `b`.
- Handle collinear features stably using the closed-form normal equation `(X_c.T @ X_c + alpha * I) w = X_c.T @ y_c`.
- Return `w` with shape `(D,)` and float scalar `b`.
