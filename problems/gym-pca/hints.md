## Hint 1 — Conceptual
Remember to **center** `X` (`Xc = X - X.mean(axis=0)`) before computing SVD or covariance. Uncentered SVD aligns the first component toward the mean offset instead of maximum variance!

## Hint 2 — Diagnostic
Using `U, S, Vt = np.linalg.svd(Xc, full_matrices=False)`: the principal axes are `Vt[:k]`, and the variance explained along each axis is `S ** 2 / (N - 1)`.

## Hint 3 — Implementation
`explained_variance_ratio` equals `(S[:k] ** 2) / np.sum(S ** 2)`. Notice `N - 1` cancels out in the ratio!
