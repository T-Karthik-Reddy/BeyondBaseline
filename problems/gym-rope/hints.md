## Hint 1: Conceptual
Each pair of features is a point on a plane. Early pairs turn quickly and encode small distances. Late pairs turn slowly and encode large ones.

## Hint 2: Diagnostic
If lengths are preserved but the values are wrong, check the pairing. Some libraries pair feature `i` with feature `i + D/2`. This problem pairs `2i` with `2i + 1`.

## Hint 3: Implementation
`angles = positions[:, None] * theta[None, :]` has shape `(T, D/2)` and broadcasts against `x[..., 0::2]` and `x[..., 1::2]`. Compute both outputs from the original `x` before you write either one.
