# Editorial: Adam Optimizer (with Bias Correction)

Adam combines **momentum** (an exponential moving average of gradients, `m`) with **adaptive per-parameter scaling** (an exponential moving average of squared gradients, `v`). Because both accumulators start at zero, early estimates are heavily biased toward zero—especially `v`, where `beta2` is typically `0.999`.

## Core Intuition and Bias Correction Math

At step `t`, the raw moving averages are:
```text
m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
v_t = beta2 * v_{t-1} + (1 - beta2) * g_t²
```
If the gradient distribution is stationary, the expected value of `v_t` is scaled by `(1 - beta2^t)`. At `t = 1` with `beta2 = 0.999`, raw `v_1 = 0.001 * g_1²`—one thousand times too small! Without dividing by `(1 - beta2^t)`, the denominator `sqrt(v_1)` shrinks by `sqrt(1000) ≈ 31.6×`, inflating the very first parameter update by roughly `31.6×`. Dividing `m` by `(1 - beta1^t)` and `v` by `(1 - beta2^t)` restores unbiased estimates early in training while smoothly converging to `1` as `t` grows.

## Exact Solution Walkthrough

Both `reference.py` and `alternative.py` follow the same discipline:
1. **Promote to `float64` and preserve caller state:** Convert `params` and `grads` with `np.asarray(..., dtype=np.float64)` (or `copy=True`) and return a new array `p - ...` so caller tensors are never mutated in place.
2. **Lazy state initialization:** Allocate `self.m` and `self.v` as zeros matching `p`'s shape on the first `step()` call so the optimizer works seamlessly for scalars, vectors, or arbitrary N-D weight tensors.
3. **Update moments and counter:** Increment `self.t`, update `m` and `v`, and compute bias-corrected `m_hat` and `v_hat`.
4. **Algebraic folding alternative:** As shown in `alternative.py`, Kingma & Ba's folded step size `alpha_t = lr * sqrt(bc2) / bc1` avoids creating two full temporary arrays (`m_hat`, `v_hat`), reducing memory bandwidth and allocation overhead when updating large parameter tensors. Note that to match the exact un-folded formula numerically, `eps` inside the denominator must also be scaled by `sqrt(bc2)` (`eps_scaled = eps * sqrt(bc2)`).

## Complexity, Edge Cases, and Failure Modes

Time and auxiliary memory are both `O(P)` per step for `P` parameters (storing `m` and `v` doubles optimizer state memory relative to plain SGD). Common failure modes include:
- **Zero gradients at `t = 1`:** `eps` prevents division by zero, so `0 / (0 + eps)` produces a safe zero update.
- **In-place mutation bugs:** Using `params -= ...` breaks callers that inspect previous weights or run gradient checks.
- **Precision loss in `float32`:** When `beta2` is close to `1` and `t` is large, `eps` placement matters—adding `eps` outside `sqrt(v_hat)` matches PyTorch and the problem specification.

## Production Lessons

When training large models, Adam's `m` and `v` buffers dominate optimizer memory, motivating `bfloat16`/8-bit optimizer states or Adafactor. Always track step count `t` inside optimizer checkpoints; resetting `t = 0` on resume silently triggers a fresh bias-correction spike unless `m` and `v` are reset alongside it.
