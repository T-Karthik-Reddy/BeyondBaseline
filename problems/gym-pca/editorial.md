# Editorial: Principal Component Analysis (PCA)

Principal Component Analysis finds the `k`-dimensional linear subspace that maximizes projected variance—equivalently, minimizes squared reconstruction error—for centered data `X` of shape `(N, D)`.

## Core Math and Intuition

After centering each column (`Xc = X - mean`), two equivalent factorizations recover the same optimal subspace:

1. **SVD:** `Xc = U Σ Vᵀ`. Rows of `Vᵀ[:k]` are orthonormal principal directions (`V_k V_kᵀ = I`), and variance ratios are `σ_i² / Σ σ_j²` (the `N - 1` factor cancels).
2. **Covariance eigendecomposition:** `C = (Xcᵀ Xc) / (N - 1) = V Λ Vᵀ`, solved with `np.linalg.eigh(C)` for guaranteed real eigenvalues.

SVD is numerically superior: forming `Xcᵀ Xc` explicitly squares the condition number from `κ(Xc)` to `κ(Xc)²`. In `float64` (~15–16 decimal digits), a matrix with `κ = 10⁸` loses precision along minor components when squared, whereas SVD retains ~8 digits.

## Solution Walkthrough

- `fit_pca(X, n_components)` casts `X` to `float64`, subtracts `mean = np.mean(X, axis=0)`, and calls thin SVD `np.linalg.svd(Xc, full_matrices=False)` to avoid allocating an `N × N` matrix when `N >> D`. It divides `s[:n_components] ** 2` by `max(total_var, 1e-12)` so constant inputs do not yield `NaN`.
- `transform(X, components, mean)` projects into latent space with `(X - mean) @ components.T` (shape `(N, k)`).
- `reconstruct(Z, components, mean)` maps back with `Z @ components + mean` (shape `(N, D)`).

The alternative forms `cov`, runs `np.linalg.eigh(cov)`, reverses the ascending order, and clamps tiny negative eigenvalues with `np.maximum(..., 0.0)`.

## Complexity

Thin SVD takes `O(N · D · min(N, D))` time and `O(min(N, D) · (N + D))` memory. Covariance eigendecomposition takes `O(N · D² + D³)`, faster only when `N >> D` and well-conditioned. Both `transform` and `reconstruct` cost `O(N · k · D)`.

## Edge Cases and Pitfalls

- **Sign ambiguity:** `+v` and `-v` define the same principal axis. Always test PCA via projection invariance, orthonormality (`V Vᵀ = I`), explained variance ratios, and reconstruction error rather than elementwise vector equality.
- **Un-centered data:** Omitting `X - mean` aligns the first component with the mean vector instead of maximum variance.
- **Zero-variance or rank-deficient matrices:** Guarding `max(total_var, 1e-12)` avoids `0 / 0 = NaN`.
- **Ascending eigenvalues:** `np.linalg.eigh` returns eigenvalues lowest-first; forgetting to reverse selects the noise subspace.

## Production Lessons

For very large datasets with small `k << min(N, D)`, libraries use randomized SVD (`O(N · D · k)`) or IncrementalPCA for streaming batches. Always fit `mean` and `components` strictly on the training split to prevent test-set leakage.
