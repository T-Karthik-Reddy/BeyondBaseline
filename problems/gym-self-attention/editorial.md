# Editorial: Masked Scaled Dot-Product Attention

```text
scores  = (Q @ Kᵀ) / sqrt(D_k)
scores  = where(allowed, scores, -inf)
weights = stable_softmax(scores, axis=-1)
output  = weights @ V
```
Setting disallowed positions to `-inf` (or a very large negative number before shifting by row max) guarantees `exp(-inf - max) = 0.0` exactly, so no future information leaks backward across autoregressive decoding steps.
