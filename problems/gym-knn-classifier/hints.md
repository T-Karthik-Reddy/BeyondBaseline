## Hint 1
Compute pairwise squared distances via `||a||² + ||b||² - 2 a·b` or broadcasting `(X_test[:, None, :] - X_train[None, :, :])`.
## Hint 2
`np.argsort(dists, axis=1)[:, :k]` gives the indices of the `k` nearest neighbors per test row.
