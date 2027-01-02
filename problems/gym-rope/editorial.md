# Editorial: Rotary Position Embeddings (RoPE)

Rotary Position Embeddings (RoPE) inject token position into query and key vectors by rotating feature pairs by a position-dependent angle. Unlike additive embeddings, RoPE makes attention logits `qᵀ k` depend strictly on relative token distance `p_q - p_k`.

## Core Math and Intuition

Partition the even last dimension `D` into `D / 2` pairs `(x[2i], x[2i + 1])` with geometric frequencies:

```text
θ_i       = base^(-2i / D)    i = 0, ..., D/2 - 1
y[2i]     = x[2i] · cos(pθ_i) - x[2i + 1] · sin(pθ_i)
y[2i + 1] = x[2i] · sin(pθ_i) + x[2i + 1] · cos(pθ_i)
```

Equivalently, treat each pair as a complex number multiplied by `exp(j · p · θ_i)`. Because 2D rotations are orthogonal (`R(α)ᵀ R(β) = R(β - α)`):
- Position `0` is the identity transformation.
- Vector norms remain unchanged (`||R(pθ) x|| = ||x||`).
- Inner products depend only on relative offset: `⟨R(p_q θ) q, R(p_k θ) k⟩ = ⟨q, R((p_k - p_q) θ) k⟩`.

Low indices rotate fast for local syntax; high indices rotate slowly for long-range context.

## Solution Walkthrough

- `apply_rope(x, positions, base=10000.0)` validates `d % 2 == 0`, raising `ValueError` for odd `D`.
- It computes `theta = base ** (-np.arange(0, d, 2) / d)` and `angles = positions[:, None] * theta[None, :]` with shape `(T, D/2)`.
- Slicing `even, odd = x[..., 0::2], x[..., 1::2]` broadcasts across arbitrary leading axes (batch, heads).
- Writing to a fresh array `out = np.empty_like(x)` avoids mutating `x` and prevents `odd` from reading overwritten `even` values.

The alternative reshapes pairs into complex numbers, multiplies by `np.exp(1j * angles)`, and stacks real and imaginary parts back.

## Complexity

Computing `cos`/`sin` takes `O(T · D)` time and memory. Applying the rotation touches every element once in `O(B · H · T · D)` time with one output allocation matching `x`.

## Edge Cases and Pitfalls

- **In-place overwrite:** Updating `x[..., 0::2]` before computing `x[..., 1::2]` breaks orthogonality and alters vector lengths.
- **Using `np.arange(T)` instead of `positions`:** Works during training, then silently breaks KV-cache decoding where `T = 1`, placing every new token at position `0`.
- **Layout mismatch:** Interleaved `(2i, 2i+1)` and split-half `(i, i + D/2)` are both valid RoPE variants, but checkpoints only match the layout they were trained with.

## Production Lessons

Inference engines precompute `(cos, sin)` tables up to `max_seq_len`, fuse RoPE into CUDA/Triton kernels alongside RMSNorm or QKV projections, and scale frequencies (NTK, YaRN, or larger `base`) to extrapolate beyond training context lengths.
