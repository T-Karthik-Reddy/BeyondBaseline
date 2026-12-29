# Editorial: SVD vs. Covariance Eigendecomposition

Two equivalent paths yield the same PCA subspace:
1. **SVD:** `Xc = U Σ Vᵀ` → rows of `Vᵀ[:k]` are principal directions, `explained_variance_ratio = σ_i² / Σ σ_j²`. Numerically better conditioned than forming `Xcᵀ @ Xc`.
2. **Covariance:** `C = (Xcᵀ @ Xc) / (N - 1)` → `np.linalg.eigh(C)`, sorted in descending eigenvalue order.

Because eigenvectors are defined only up to sign flip (`±v`), always test PCA via orthonormality (`V Vᵀ = I`), explained variance ratio, and reconstruction error rather than elementwise vector equality.
