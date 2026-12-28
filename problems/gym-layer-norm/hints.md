## Hint 1 — Conceptual
Unlike BatchNorm (which normalizes across the batch dimension), LayerNorm normalizes independently across the feature dimension `axis=-1` for every single token.

## Hint 2 — Diagnostic
Remember to pass `keepdims=True` to `mean` and `var` so `(B, T, D) - (B, T, 1)` broadcasts cleanly without silently broadcasting across axes.

## Hint 3 — Implementation
Use `np.var(x, axis=-1, keepdims=True)` (which defaults to `ddof=0`) and place `eps` **inside** the square root: `np.sqrt(var + eps)`.
