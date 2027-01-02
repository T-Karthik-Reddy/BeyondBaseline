## Hint 1: Conceptual
For a single batch flattened to `X` of shape `(N, d_in)` and `G = grad_y` of shape `(N, d_out)`, introduce the low-rank intermediate `H = X @ A.T` of shape `(N, r)`. The adapter branch is simply `Y_delta = scale * (H @ B.T)`.

## Hint 2: Diagnostic
If your gradients are off by a constant factor, check that both `grad_A` and `grad_B` include `scale = alpha / r`. If shapes are transposed, verify that `grad_B` has shape `(d_out, r)` (`G.T @ H`) and `grad_A` has shape `(r, d_in)` (`B.T @ G.T @ X`).

## Hint 3: Implementation
Flatten leading dimensions with `x2 = x.reshape(-1, d_in)` and `g2 = grad_y.reshape(-1, d_out)`. Then:
- `grad_B = scale * (g2.T @ (x2 @ A.T))`
- `grad_A = scale * ((g2 @ B).T @ x2)`
Both expressions avoid allocating any `(d_out, d_in)` matrix.
