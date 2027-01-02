# Editorial: Modified Gram-Schmidt QR & Least Squares

Reduced QR factorization decomposes an `m x n` matrix `A` (with `m >= n`) into an `m x n` matrix `Q` with orthonormal columns (`Q.T @ Q = I_n`) and an `n x n` upper-triangular matrix `R`. Because `Q` preserves Euclidean norms, least squares simplifies immediately:

```text
min_x ||A x - b||_2 = min_x ||Q R x - b||_2 = min_x ||R x - Q.T b||_2
```

Since `R` is upper-triangular and full-rank, solving `R x = Q.T b` requires only a single back-substitution pass from the last row up to row 0.

## Why Modified Gram-Schmidt Beats Classical Gram-Schmidt
In exact arithmetic, Classical Gram-Schmidt (CGS) and Modified Gram-Schmidt (MGS) are identical. In floating-point arithmetic, they behave very differently on ill-conditioned matrices:
- **CGS** computes every projection against the *original* column `a_k`, so rounding errors accumulate without being re-projected out. Loss of orthogonality scales as `O(eps * kappa(A)^2)`.
- **MGS** subtracts each component `r[j, k] * q_j` from the working residual *immediately* before computing the next projection (equivalently, subtracting `q_i`'s component from all remaining columns `V[:, i+1:]`). Loss of orthogonality improves to `O(eps * kappa(A))`.

## Complexity Analysis
- **Modified Gram-Schmidt QR:** `O(m * n^2)` FLOPs (`~2 m n^2` floating-point operations) and `O(m * n)` space for the reduced factors.
- **Back-substitution:** `O(n^2)` time and `O(n)` space.
- **Total least-squares solve:** `O(m * n^2)`.

Note that forming the normal equations `A.T @ A` costs half as many FLOPs (`~m n^2`), which is why classical statistics texts mention it, yet it squares the condition number from `kappa(A)` to `kappa(A)^2`, losing twice as many decimal digits of precision.

## Edge Cases
- **Ill-conditioned matrices:** Matrices like Vandermonde or near-collinear feature matrices expose CGS orthogonality drift immediately while MGS stays accurate within tolerance.
- **Rank-deficient matrices:** If a column lies in the span of earlier columns, its residual norm collapses to `<= 1e-12`. Raising `ValueError` avoids dividing by near-zero noise and filling `Q` with garbage unit vectors.
- **Square matrices (`m == n`):** Must work seamlessly alongside tall rectangular matrices (`m > n`).
- **Immutability:** Always copy `A` into a working buffer `V` so the caller's matrix is never mutated in place.
- **Zero diagonal in `R`:** `back_substitution` must explicitly guard against `|R[i, i]| <= 1e-12` to prevent `inf`/`NaN` propagation.

## Production Pitfalls
- **Using CGS on collinear features:** Feature pipelines with polynomial expansions or correlated embeddings quickly lose orthogonality under CGS.
- **Forgetting non-negative diagonal convention:** Unique QR factorization requires `R[i, i] >= 0`; flipping the sign of `Q[:, i]` and `R[i, i:]` ensures canonical factors (especially important when comparing against Householder QR).
- **Householder vs MGS at extreme condition numbers:** Even MGS loses orthogonality when `kappa(A)` approaches `1e10`. Production LAPACK routines (`np.linalg.qr`, `scipy.linalg.qr`) use **Householder reflections**, which maintain orthogonality to `O(eps)` independent of `kappa(A)`.

## Alternative Formulation
The alternative solution implements **Householder QR** factorization using orthogonal reflector matrices `H = I - 2 v v.T / (v.T @ v)` and enforces non-negative diagonal entries on `R` by flipping signs of corresponding rows/columns of `R` and `Q`.
