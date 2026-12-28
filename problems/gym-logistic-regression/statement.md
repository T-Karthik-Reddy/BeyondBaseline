# Logistic Regression (Stable BCE)

Implement binary logistic regression from scratch using **NumPy** only:

1. `sigmoid(z: np.ndarray) -> np.ndarray`
   - Must stay finite and exact for extreme logits including `-1000` and `+1000` (no `exp overflow` warnings or NaNs).
2. `bce_loss(logits: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, l2: float = 0.0) -> float`
   - Computes mean binary cross-entropy directly from logits plus optional L2 penalty `(λ / (2N)) · ||w||²` (note: bias is NOT regularized).
   - Hint: `max(z, 0) - z · y + log(1 + exp(-|z|))`.
3. `fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 600, l2: float = 0.0) -> tuple[np.ndarray, float]`
   - Initializes `w = np.zeros(D)`, `b = 0.0`, performs `steps` updates of gradient descent on the L2-regularized BCE loss, and returns `(w, b)`.

## Constraints
- Use `numpy` only.
- Probabilities must lie in `[0, 1]` and remain finite at `±1000`.
