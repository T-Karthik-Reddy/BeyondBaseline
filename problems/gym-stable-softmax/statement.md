# Stable Softmax & Cross-Entropy

Implement three core primitives from scratch using **NumPy** only:

1. `softmax(logits: np.ndarray) -> np.ndarray`
   - Computes row-wise softmax for a 1D `(C,)` or 2D `(N, C)` array of logits.
   - Must stay numerically finite even for extreme values such as `1000.0` or `-1000.0`.
   - Must preserve exact input shape and satisfy shift invariance: `softmax(z + c) == softmax(z)`.

2. `cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float`
   - Computes mean cross-entropy loss across a batch of shape `(N, C)` given integer class indices `targets` of shape `(N,)`.
   - Must use the **log-sum-exp** trick rather than `np.log(softmax(logits))`, avoiding `log(0) -> -inf / NaN` on sharp logits.
   - Return a Python `float`.

3. `cross_entropy_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray`
   - Returns the analytical gradient `∂L / ∂logits` of shape `(N, C)` matching the mean loss.

## Constraints
- Use `numpy` only (no SciPy `softmax` or `logsumexp`).
- All outputs must be finite (`np.isfinite`).
- Analytical gradient is checked against central finite differences.
