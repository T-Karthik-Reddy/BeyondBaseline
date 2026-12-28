## Hint 1 — Conceptual
Define the residual vector `err = X @ w + b - y`. Mean squared error is simply `np.mean(err ** 2)`.

## Hint 2 — Diagnostic
Watch the factor of `2 / N` when differentiating `(err ** 2).mean()`. Missing the `2` slows convergence by half and fails the exact gradient check.

## Hint 3 — Implementation
`dw = (2.0 / n) * (X.T @ err)` and `db = (2.0 / n) * np.sum(err)`.
