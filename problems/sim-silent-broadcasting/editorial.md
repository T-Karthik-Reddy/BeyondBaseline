# Editorial: Preventing Silent Tensor & Shape Bugs in NumPy

NumPy broadcasting, axis defaults, and view aliasing are designed for flexibility, which turns small shape or mutation mistakes into silent numerical corruption. All three bugs in this residual MLP pass naive positive-input checks while destroying loss values, sample independence, and residual skips.

## Root Causes & Math

1. **The `(N,) - (N, 1)` broadcasting trap (`broadcast-residual`, `losses.py`)**: NumPy aligns shapes right-to-left and stretches dimensions of size `1`. Subtracting `preds` of shape `(N,)` from `targets` of shape `(N, 1)` implicitly promotes `(N,)` to `(1, N)` and yields an `(N, N)` pairwise difference matrix. The returned loss averages `N²` cross-sample errors instead of `N` elementwise residuals, and `grad` returns shape `(N, N)` instead of `(N,)`.
2. **LayerNorm along the wrong axis (`wrong-norm-axis`, `layers.py`)**: Layer normalization normalizes each sample independently across its feature dimension: `μ_i = mean_j(x_{i,j})`, `σ_i² = var_j(x_{i,j})`, `y_{i,j} = γ_j · (x_{i,j} - μ_i) / √(σ_i² + ε) + β_j`. The mutant reduces over `axis=0`, coupling independent rows in the batch like BatchNorm. Changing one example alters every other example's output, and single-sample inference collapses to zero variance.
3. **In-place aliasing on residual skips (`aliased-update`, `model.py`)**: Assigning `skip = x` and `h = x` creates two references to the exact same NumPy buffer. Executing `h[h < 0.0] = 0.0` mutates both `skip` and the caller's original `x`, wiping out negative features before `skip + delta` is computed.

## Solution Walkthrough

- **`losses.py`**: Cast both inputs to `float64`, flatten via `reshape(-1)`, and raise `ValueError` if `p_flat.shape != t_flat.shape`. Compute `diff = p_flat - t_flat`, scalar `loss = float(np.mean(diff ** 2))`, and reshape `((2.0 * diff) / diff.size)` back to `preds_arr.shape` for exact gradient geometry.
- **`layers.py`**: Compute `mean` and `var` strictly along `axis=-1` with `keepdims=True`, preserving sample independence for arbitrary batch sizes and higher-rank tensors `(B, T, D)`.
- **`model.py`**: Isolate the skip tensor with `skip = np.array(x, dtype=np.float64, copy=True)`, keep normalization and activations out-of-place (`np.maximum(0.0, h @ w1 + b1)`), and return `skip + delta` without touching the caller's buffer.

## Complexity & Tradeoffs

Flattening in `losses.py` is `O(1)` for contiguous views and guarantees `O(N)` arithmetic instead of the catastrophic `O(N²)` blow-up from accidental broadcasting. Defensive copying in `residual_block` adds `O(B · D)` memory per block—negligible compared to silent gradient corruption from shared mutable state.

## Edge Cases & Diagnostic Pitfalls

- **Positive-only smoke tests miss aliasing**: If inputs have no negatives, `h[h < 0.0] = 0.0` is a no-op. Include negative entries and assert caller-input immutability (`np.array_equal(x, x_before)`).
- **Row-perturbation test**: Perturb row `1` and assert row `0` of `layer_norm(x)` is bitwise unchanged to catch `wrong-norm-axis`.

## Production Lesson

Explicitly validate shapes in loss functions, verify per-sample invariance for feature-axis normalizations, and avoid in-place mutations across skip connections or shared input buffers.
