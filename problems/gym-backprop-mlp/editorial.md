# Editorial: Matrix-Form Chain Rule

Always check **two things** when debugging backprop by hand:
1. **Shapes:** `dW` must match `W` identically (`(H, O)` for `W2`, `(D, H)` for `W1`).
2. **Reduction factor:** `np.mean((y_hat - y) ** 2)` divides by `y.size = N * O`, so the seed gradient is `(2 / y.size) * (y_hat - y)`.

Running central finite differences `(f(θ + ε) - f(θ - ε)) / (2ε)` with `float64` catches sign errors, missing `2/N` factors, and wrong activation derivatives instantly.
