## Hint 1 — Conceptual
Splitting `sigmoid(z)` into `z >= 0` (`1 / (1 + exp(-z))`) and `z < 0` (`exp(z) / (1 + exp(z))`) guarantees every exponential has a non-positive argument.

## Hint 2 — Diagnostic
For binary cross-entropy, computing `log(p)` where `p = sigmoid(z)` collapses to `log(0)` when `|z| > 750`. Use the algebraic identity `np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))`.

## Hint 3 — Implementation
Gradient w.r.t. `w` is `(X.T @ (p - y)) / n + (l2 / n) * w`, and w.r.t. `b` is `np.mean(p - y)`.
