# Linear Regression with Gradient Descent

Implement vectorized linear regression training from scratch using **NumPy**:

1. `mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float`
   - Computes `L(w, b) = (1 / N) · Σ (x_iᵀ w + b - y_i)²`.
2. `compute_gradients(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> tuple[np.ndarray, float]`
   - Returns `(dw, db)` for the MSE loss above.
3. `fit_linear_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 800) -> tuple[np.ndarray, float, list[float]]`
   - Initializes `w = np.zeros(D)`, `b = 0.0`.
   - Runs `steps` iterations of batch gradient descent and returns `(w, b, loss_history)` where `loss_history` contains the loss at each step (length `steps`).

## Constraints
- Use `numpy` only (no `np.linalg.lstsq`, no scikit-learn).
- Loss history must decrease monotonically on well-conditioned data with `lr=0.05`.
