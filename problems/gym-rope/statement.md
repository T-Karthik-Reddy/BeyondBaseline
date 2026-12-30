# Rotary Position Embeddings (RoPE)

Most open LLMs mark token positions by **rotating** the query and key vectors. Implement it with **NumPy** only.

## `apply_rope(x, positions, base=10000.0)`
- `x`: shape `(..., T, D)` with an even `D`. There can be any number of leading axes, such as batch and heads.
- `positions`: shape `(T,)`, the position of each token. They do not have to start at 0.
- Return a new array with the shape of `x`. Do not change `x`.

Treat neighbouring features as pairs `(x[2i], x[2i+1])` and rotate each pair by the angle `p · θᵢ`:
```text
θᵢ         = base^(−2i / D)          i = 0 … D/2 − 1
y[2i]      = x[2i]·cos(pθᵢ) − x[2i+1]·sin(pθᵢ)
y[2i + 1]  = x[2i]·sin(pθᵢ) + x[2i+1]·cos(pθᵢ)
```
Raise `ValueError` if `D` is odd.

## What is tested
- Position 0 changes nothing, and rotation never changes a vector's length.
- The score `q·k` depends only on the **distance** between the two positions.
- Decoding one token at position 7 gives the same result as row 7 of the full sequence. A KV-cache depends on this.
