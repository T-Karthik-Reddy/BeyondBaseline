## Hint 1 — Conceptual
Start from the output loss: `dy_hat = (2.0 / y.size) * (y_hat - y)`. Note `y.size == N * O` because `np.mean` averages over both batch and output dimensions.

## Hint 2 — Diagnostic
For `h1 = tanh(z1)`, the local derivative is `1 - h1 ** 2` (NOT `1 - z1 ** 2`). Reusing `h1` from cache avoids recomputing `tanh(z1)`.

## Hint 3 — Implementation
- `dW2 = h1.T @ dy_hat`, `db2 = dy_hat.sum(axis=0)`
- `dh1 = dy_hat @ W2.T`, `dz1 = dh1 * (1.0 - h1 ** 2)`
- `dW1 = X.T @ dz1`, `db1 = dz1.sum(axis=0)`
