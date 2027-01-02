# Modified Gram-Schmidt QR & Least Squares

Solving linear least squares `min_x ||A x - b||_2` via the normal equations `A.T @ A x = A.T @ b` squares the condition number `kappa(A)` to `kappa(A)^2`, amplifying floating-point error on ill-conditioned design matrices. Reduced QR factorization `A = Q R` solves the problem directly without squaring `kappa(A)`.

Implement three functions from scratch in **NumPy** only. Do **not** call `np.linalg.qr`, `np.linalg.svd`, `np.linalg.lstsq`, or `np.linalg.solve` (only basic array operations and norms/dots).

## 1. `modified_gram_schmidt(A)`
- `A`: 2D float array of shape `(m, n)` with `m >= n >= 1`.
- Raise `ValueError` if `A.ndim != 2`, `m < n`, `n < 1`, or if `A` is numerically rank-deficient (`r_kk <= 1e-12`).
- Return `(Q, R)` as `float64` arrays:
  - `Q` of shape `(m, n)` with orthonormal columns (`||Q.T @ Q - I_n|| < 1e-10`).
  - `R` of shape `(n, n)` upper-triangular (`R[i, j] == 0` for `i > j`) with non-negative diagonal entries.
  - Exact reconstruction `||A - Q @ R|| < 1e-10`.
- Do not modify `A`.

## 2. `back_substitution(R, y)`
- `R`: 2D upper-triangular array of shape `(n, n)`.
- `y`: 1D array of shape `(n,)`.
- Raise `ValueError` on shape mismatch or if any diagonal entry has `|R[i, i]| <= 1e-12`.
- Return `x` of shape `(n,)` (`float64`) solving `R @ x = y`.

## 3. `qr_least_squares(A, b)`
- `A`: 2D array of shape `(m, n)` with `m >= n >= 1`.
- `b`: 1D array of shape `(m,)`.
- Solve `min_x ||A x - b||_2` via `Q, R = modified_gram_schmidt(A)` and `back_substitution(R, Q.T @ b)`.
- Return `x` of shape `(n,)` (`float64`). Raise `ValueError` on invalid shapes or rank deficiency.

## What is tested
- Reconstruction accuracy `||A - Q @ R|| < 1e-10`, upper-triangular `R`, and non-negative diagonal on random rectangular matrices.
- Orthogonality `||Q.T @ Q - I|| < 1e-10` on both well-conditioned and **ill-conditioned** matrices (where classical Gram-Schmidt loses orthogonality!).
- Exact back-substitution solution `R @ x == y`.
- Least-squares solution matches `np.linalg.lstsq` and satisfies the normal-equation residual orthogonality `A.T @ (A @ x - b) == 0`.
- Rank-deficient and invalid-shape inputs raise `ValueError`, and `A` is not modified.
