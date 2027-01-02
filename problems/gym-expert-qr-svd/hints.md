## Hint 1: Conceptual
In **classical** Gram-Schmidt (CGS), you project the original column `a_k` against all previous `q_0 .. q_{k-1}` simultaneously. In **modified** Gram-Schmidt (MGS), you maintain a mutable residual vector `v` and immediately subtract each projection `q_j * (q_j.T @ v)` from `v` before computing the next projection against `q_{j+1}`. This drastically reduces orthogonality loss on ill-conditioned matrices.

## Hint 2: Diagnostic
If your orthogonality error `||Q.T @ Q - I||` jumps above `1e-8` on the ill-conditioned test matrix (e.g., Hilbert/Vandermonde), you are probably still computing `r = q_j @ A[:, k]` instead of `r = q_j @ v` against the updated residual `v` (or updating `V[:, k+1:]` in-place after extracting `q_k`).

## Hint 3: Implementation
In `back_substitution(R, y)`, loop `i` from `n - 1` down to `0`:
```python
x[i] = (y[i] - np.dot(R[i, i + 1:], x[i + 1:])) / R[i, i]
```
In `qr_least_squares`, compute `Q, R = modified_gram_schmidt(A)` and return `back_substitution(R, Q.T @ b)`.
