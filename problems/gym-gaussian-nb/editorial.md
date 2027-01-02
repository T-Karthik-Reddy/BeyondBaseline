# Editorial: Gaussian Naive Bayes (Log-Space)

## Core Intuition & Math

Gaussian Naive Bayes applies Bayes' theorem assuming features `xⱼ` are conditionally independent Gaussians given class `c`:

`P(c | x) ∝ P(c) × ∏ⱼ N(xⱼ | μ_{c,j}, σ²_{c,j})`

In high dimensions, multiplying raw densities underflows `float64` (`≈ 1e-308`) to `0.0`. Working in log-space turns products into stable sums:

`log P(c, x) = log P(c) − 0.5 × Σⱼ [ log(2π σ²_{c,j}) + (xⱼ − μ_{c,j})² / σ²_{c,j} ]`

Converting log-joint scores into normalized log-posteriors uses the **log-sum-exp** trick: subtracting each row's maximum `m` before `exp` keeps the largest exponent at `exp(0) = 1.0`, avoiding both overflow and total underflow.

## Algorithm Walkthrough

1. **Sorted classes:** Extract `classes = np.sort(np.unique(y_train))` so `log_probs` columns follow deterministic label order.
2. **Allocate joint matrix:** Create `joint` of shape `(len(X_test), len(classes))` as `float64`.
3. **Fit and score per class:** For each index `idx` and label `c`:
   - Slice `Xc = X_train[y_train == c]`.
   - Compute `mu = Xc.mean(axis=0)` and `var = Xc.var(axis=0) + var_smoothing`.
   - Compute `log_prior = np.log(len(Xc) / len(X_train))`.
   - Compute broadcasted Gaussian `log_lik` across `X_test`, sum over `axis=1`, and store `log_prior + log_lik` in `joint[:, idx]`.
4. **Log-sum-exp:** Compute `m = np.max(joint, axis=1, keepdims=True)` and `log_norm = m + np.log(np.sum(np.exp(joint - m), axis=1, keepdims=True))`, yielding `log_probs = joint - log_norm`.
5. **Predict:** Return `classes[np.argmax(log_probs, axis=1)].astype(np.int64), log_probs`.

## Complexity

For `N` train rows, `M` test rows, `D` features, and `C` classes:

- **Time:** `O(N × D + C × M × D)`.
- **Space:** `O(M × (D + C))` for broadcasted residuals and output probabilities.

## Edge Cases & Numerical Pitfalls

- **Zero variance:** Constant features yield `var = 0.0`, causing division by zero and `log(0) = -inf`. `var_smoothing` (default `1e-9`) prevents both.
- **Arbitrary integer labels:** Indexing back through `classes` supports negative or non-contiguous labels (e.g., `[-5, 2, 10]`).
- **Single-sample class:** `Xc.var(axis=0)` (`ddof=0`) produces `0.0`, not `NaN` (`ddof=1`).

## Production Lessons

`scikit-learn`'s `GaussianNB` scales `var_smoothing` by the maximum feature variance (`var_smoothing * max_var`), whereas this version adds an absolute floor. When unscaled features span orders of magnitude, relative smoothing is safer. Also cache fitted `(mu, var, log_prior)` parameters once rather than recomputing them on every inference request.
