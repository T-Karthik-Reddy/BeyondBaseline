# Editorial: Stable Softmax, Log-Sum-Exp, and Exact Gradients

## Why the Naive Formula Breaks

Evaluating `exp(z) / sum(exp(z))` directly fails in IEEE 754 `float64` as soon as any logit exceeds roughly `709.78`, because `exp(710)` overflows to `inf` and `inf / inf` produces `NaN`. The opposite extreme fails just as quietly: when every logit is around `-1000`, every `exp(z)` underflows to `0.0`, producing `0.0 / 0.0 = NaN`.

Even when `softmax` itself stays finite, computing cross-entropy as `-log(softmax(z)[y])` loses precision on sharp logits such as `[1000, 0, -1000]`. Non-target probabilities round down to exact zero, or a wrong target with probability below `1e-324` turns into `log(0) = -inf` instead of its true finite loss of roughly `2000.0`.

## The Shift-Invariant Walkthrough

Subtracting the row maximum `m = max_j(z_j)` leaves softmax mathematically unchanged because `exp(m)` cancels between numerator and denominator:

```text
softmax(z)_c = exp(z_c - m) / sum_j exp(z_j - m)
```

Every shifted exponent is at most `0`, so `exp(z_j - m)` lies in `[0, 1]`, overflow is impossible, and at least one term equals `exp(0) = 1.0`, so the denominator can never underflow to zero.

For `cross_entropy_loss`, the reference implementation computes log-sum-exp directly in shifted space without materializing probabilities:

```text
L_i = log(sum_j exp(z_{i,j} - m_i)) - (z_{i, y_i} - m_i)
```

Because `m_i` cancels analytically between `log_sum_exp` and the target logit `correct_logits`, taking `np.mean` over the batch gives the exact loss in `float64` even when logits span thousands of units.

For `cross_entropy_grad`, differentiating `log_sum_exp - z_y` cancels the chain rule terms cleanly to:

```text
∂L / ∂z_{i,c} = (p_{i,c} - 1[c == y_i]) / N
```

Dividing by `N` (`x.shape[0]`) is critical so the gradient matches the mean loss rather than the sum loss.

## Complexity and Tradeoffs

All three primitives run in `O(N · C)` time and `O(N · C)` memory with two passes over each row (one max reduction, one sum-of-exp reduction). Using `float64` up front prevents premature overflow in `float16`/`float32` inputs at the cost of extra bandwidth.

## Edge Cases and Production Lessons

- **Shape preservation:** Always pass `axis=-1, keepdims=True` so both 1D `(C,)` and 2D `(N, C)` inputs broadcast cleanly.
- **No-copy aliasing:** In `cross_entropy_grad`, call `probs.copy()` before subtracting `1.0` at target indices so callers reusing probabilities are never mutated.
- **Production kernels:** PyTorch's `F.cross_entropy` and JAX's `optax.softmax_cross_entropy` fuse log-sum-exp with backward passes in a single kernel—and GPU Flash/online softmax tracks a running `(max, sum_exp)` pair to avoid materializing the full row in HBM.
