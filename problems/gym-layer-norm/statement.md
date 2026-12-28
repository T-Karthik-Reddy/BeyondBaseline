# Layer Normalization (Forward & Affine)

Implement `layer_norm(x, gamma, beta, eps=1e-5)` for Transformer hidden states using **NumPy** only.

## Specification
- Input `x`: shape `(..., D)` (must work for both 2D `(B, D)` and 3D `(B, T, D)` tensors).
- `gamma`: shape `(D,)` learnable scale.
- `beta`: shape `(D,)` learnable shift.
- Normalize over the **last axis** using the **population variance** (`ddof=0`):
```text
x_hat = (x - μ) / sqrt(σ² + eps)
y     = gamma * x_hat + beta
```

## Mathematical Invariants Tested
- Zero mean and unit variance (up to `eps`) when `gamma=1`, `beta=0`.
- Exact shift invariance: adding any constant per token vector yields identical output.
- Handles constant vectors (zero variance) cleanly without `NaN` or `inf`.
