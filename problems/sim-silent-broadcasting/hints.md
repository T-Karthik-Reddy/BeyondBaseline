## Hint 1 — Conceptual
NumPy never raises an error when subtracting `(N,)` from `(N, 1)`—it silently produces an `(N, N)` outer-difference matrix whose mean is still a scalar float.

## Hint 2 — Diagnostic
Test `mse_loss_and_grad(np.array([1., 2., 3.]), np.array([[1.], [2.], [3.]]))` — the true MSE is `0.0`, whereas `(3,) - (3, 1)` yields `1.3333`. Test `layer_norm` with two distinct rows and check `out.mean(axis=-1)`. Test `residual_block` on inputs containing negative values and verify `x` is untouched.

## Hint 3 — Implementation
In `losses.py`, check shapes/sizes and flatten both `preds` and `targets` to 1D `(N,)` before computing `diff`, then reshape the gradient back to `preds_arr.shape`. In `layers.py`, use `axis=-1, keepdims=True`. In `model.py`, remove `h[h < 0.0] = 0.0` and copy `x`.
