# Editorial: LayerNorm vs. BatchNorm

LayerNorm is independent of batch size and sequence length because statistics are computed strictly along `axis=-1` (the embedding dimension `D`):
```text
μ  = (1 / D) · Σ x_j
σ² = (1 / D) · Σ (x_j - μ)²
```
Notice the distinction between `sqrt(var + eps)` (standard PyTorch `F.layer_norm`) and `sqrt(var) + eps`: putting `eps` inside the square root keeps the derivative bounded as `σ² → 0`.
