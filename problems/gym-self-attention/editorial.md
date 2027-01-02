# Editorial: Masked Scaled Dot-Product Attention

Scaled dot-product attention is the core building block of every Transformer. Given queries `Q` `(..., T_q, D_k)`, keys `K` `(..., T_k, D_k)`, and values `V` `(..., T_k, D_v)`, each query computes a normalized weighted sum of values.

## Core Math and Intuition

```text
scores  = (Q @ Kᵀ) / sqrt(D_k)
scores  = where(allowed, scores, -inf)
weights = softmax(scores, axis=-1)
output  = weights @ V
```

Dividing by `sqrt(D_k)` keeps logit variance bounded. When entries of `q` and `k` have zero mean and unit variance, `qᵀ k` has variance `D_k`; without scaling, large `D_k` pushes softmax into flat saturation with vanishing gradients.

For numerical stability on large logits, subtract the row maximum before exponentiating:

```text
softmax(x)_j = exp(x_j - max(x)) / Σ_m exp(x_m - max(x))
```

This shift leaves softmax mathematically unchanged while ensuring every exponent argument is `≤ 0`, preventing `exp` overflow.

## Solution Walkthrough

- `scaled_dot_product_attention` casts `Q`, `K`, `V` to `float64` and computes `(Q @ np.swapaxes(K, -1, -2)) / np.sqrt(d_k)`, supporting arbitrary leading batch/head axes.
- With `causal=True`, `np.tril(np.ones((t_q, t_k), dtype=bool))` allows `j <= i` and sets future positions (`j > i`) to `-np.inf`.
- When `mask` is supplied (`True` = keep, `False` = mask out), `np.where(mask, scores, -np.inf)` combines cleanly with any causal mask.
- `_stable_softmax` shifts by `np.max(scores, axis=-1, keepdims=True)`, exponentiates, and divides by the row sum. Masked entries produce `exp(-inf - max) = 0.0` exactly, guaranteeing zero future leakage.

The alternative adds `-1e9` instead of `-np.inf`. While usually safe, extreme logits can interact with `-1e9`; `-np.inf` enforces strictly zero probability at any scale.

## Complexity

Computing `scores` and `weights @ V` costs `O(T_q · T_k · D_k + T_q · T_k · D_v)` time per head. Materializing the attention matrix uses `O(T_q · T_k)` memory—the quadratic bottleneck for long sequences.

## Edge Cases and Pitfalls

- **All-masked rows:** If every entry in a row is `-np.inf`, `(-inf) - (-inf)` produces `NaN`. Ensure every query can attend to at least one valid key.
- **Inverted mask convention:** Confusing `True = keep` with `True = mask` silently blanks out the wrong tokens.
- **Masking post-softmax:** Zeroing weights after softmax breaks row-sum conservation (`sum < 1.0`) unless re-normalized; always mask *before* softmax.

## Production Lessons

Standard attention is HBM bandwidth-bound at long contexts because it materializes the `T_q × T_k` matrix. Production systems use FlashAttention (tiled online softmax in SRAM with `O(T)` memory) and KV caching during autoregressive decoding so each new step reuses past keys and values.
