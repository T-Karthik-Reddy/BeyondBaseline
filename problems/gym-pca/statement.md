# Principal Component Analysis (PCA)

Implement `fit_pca(X, n_components)` and `reconstruct(X, components, mean)` using **NumPy** only:

1. `fit_pca(X: np.ndarray, n_components: int) -> dict`
   - Center `X` by subtracting column means `mean`.
   - Compute the top `n_components` orthonormal principal directions (rows of `components`, shape `(k, D)`).
   - Return:
     ```python
     {
         "mean": np.ndarray,                     # shape (D,)
         "components": np.ndarray,               # shape (k, D), orthonormal rows
         "explained_variance_ratio": np.ndarray, # shape (k,), descending order
     }
     ```
2. `transform(X: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray`
   - Projects `X` into the `k`-dimensional subspace: `(X - mean) @ components.T`.
3. `reconstruct(Z: np.ndarray, components: np.ndarray, mean: np.ndarray) -> np.ndarray`
   - Reconstructs data back to original space: `Z @ components + mean`.

## Note on Sign Ambiguity
Principal component signs (`+v` vs `-v`) are mathematically equivalent! Grading checks **subspace projection invariance**, orthonormality (`V @ V.T == I`), explained variance ratios, and exact reconstruction error — never brittle eigenvector signs.
