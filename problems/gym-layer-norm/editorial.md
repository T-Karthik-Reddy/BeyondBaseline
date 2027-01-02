# Editorial: LayerNorm vs. BatchNorm

Layer Normalization (LayerNorm) stabilizes Transformer training by normalizing activations across the feature dimension `D` independently for each token. Unlike BatchNorm, it does not compute statistics across the batch or sequence axes, so its behavior is identical during training and single-token autoregressive inference and requires no running mean/variance buffers.

## Core Intuition & Math

For an input tensor `x` of shape `(..., D)`, LayerNorm reduces strictly over the last axis (`axis=-1`) using the **population variance** (`ddof=0`):

```text
μ     = (1 / D) · Σ_j x_j
σ²    = (1 / D) · Σ_j (x_j - μ)²
x_hat = (x - μ) / sqrt(σ² + eps)
y     = gamma * x_hat + beta
```

Here `gamma` and `beta` have shape `(D,)` and broadcast naturally over any leading dimensions—whether 2D `(B, D)` or 3D `(B, T, D)`. Centering by `μ` and scaling by `1 / sqrt(σ² + eps)` restores zero mean and unit variance (up to `eps`) per token vector, while `gamma` and `beta` let the network recover any desired scale and shift.

Note **shift invariance**: adding any constant `c` to every element of a token vector shifts `μ` by `c`, leaves `x - μ` and `σ²` unchanged, and produces the exact same output `y`.

## Solution Walkthrough

1. Cast `x`, `gamma`, and `beta` to `float64` for numerical stability.
2. Compute `mean = np.mean(arr, axis=-1, keepdims=True)` and `var = np.var(arr, axis=-1, keepdims=True)` (NumPy defaults to `ddof=0`).
3. Normalize via `(arr - mean) / np.sqrt(var + eps)` and apply the affine transform `g * normed + b`.

The **alternative solution** computes `centered = arr - mean`, derives `var = np.sum(centered ** 2, axis=-1, keepdims=True) / d`, and multiplies by `inv_std = 1.0 / np.sqrt(var + eps)`—reusing `centered` directly to avoid subtracting `mean` twice.

## Complexity

LayerNorm requires `O(D)` work per token vector—`O(N · D)` total for `N` tokens—with a constant number of passes over the last axis. It allocates `O(N)` memory for the reduced statistics and `O(N · D)` for the normalized output.

## Edge Cases & Pitfalls

- **`sqrt(var + eps)` vs `sqrt(var) + eps`:** Adding `eps` *inside* the square root matches PyTorch's `F.layer_norm` and keeps the gradient finite and bounded as `σ² → 0`.
- **Constant vectors (`σ² = 0`):** Yield `x - μ = 0` and `sqrt(eps) > 0`, cleanly producing `x_hat = 0` and `y = beta` with no `NaN` or `inf`.
- **Sample vs. population variance:** Passing `ddof=1` breaks exact variance matching and divides by zero when `D = 1`.
- **Missing `keepdims=True`:** Without it, broadcasting fails on 2D and 3D inputs or silently aligns the wrong axis when `B == D`.

## Production Lessons

In modern LLMs, LayerNorm is typically fused into a single GPU kernel to avoid extra HBM round-trips, and many architectures (LLaMA, Gemma) adopt **RMSNorm**—dropping mean subtraction and `beta` to save memory traffic while preserving comparable training stability.
