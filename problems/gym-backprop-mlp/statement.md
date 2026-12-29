# Backpropagation with Gradient Checks

Implement forward and backward propagation for a 2-layer MLP (`Linear → tanh → Linear → MSE`) using **NumPy** only:

```text
z1 = X @ W1 + b1       # (N, H)
h1 = tanh(z1)          # (N, H)
y_hat = h1 @ W2 + b2   # (N, O)
loss = mean((y_hat - y)²)
```

Implement:
1. `forward(X, W1, b1, W2, b2) -> tuple[np.ndarray, dict]`
   - Returns `(y_hat, cache)` where `cache` stores intermediates needed for backprop.
2. `mse_loss(y_hat, y) -> float`
   - Mean squared error over **all** `N * O` entries.
3. `backward(y, y_hat, cache) -> dict`
   - Returns exact analytical gradients: `{"dW1": ..., "db1": ..., "dW2": ..., "db2": ...}`.

## Grading
Every gradient tensor (`dW1`, `db1`, `dW2`, `db2`) is checked against **central finite differences** (`eps = 1e-6`), plus a sanity-check training loop proving loss drops sharply on a fixed batch.
