# Editorial: Speculative Decoding Rejection Sampling

Speculative decoding turns memory-bandwidth-bound autoregressive decoding into compute-efficient parallel verification without changing the model's output distribution. A small draft model proposes `K` tokens from `q`, and the target model evaluates all `K + 1` next-token distributions `p` in a single forward pass.

## Proof of Exact Distribution Preservation
For any single verification step and any token `x` in vocabulary `V`:
- Probability of proposing `x` and accepting it:
  `q(x) * min(1, p(x) / q(x)) = min(q(x), p(x))`
- Probability of rejecting *some* draft token:
  `R = 1 - sum_y min(q(y), p(y)) = sum_y (p(y) - min(q(y), p(y))) = sum_y max(0, p(y) - q(y))`
- On rejection, we draw from `r(x) = max(0, p(x) - q(x)) / R`.
- Total marginal probability of emitting token `x`:
  `min(q(x), p(x)) + R * (max(0, p(x) - q(x)) / R) = min(q(x), p(x)) + max(0, p(x) - q(x)) = p(x)`

Because this identity holds for every `x`, the output distribution matches the target model exactly, regardless of how inaccurate the draft model is. The draft model quality only affects the expected acceptance rate `1 - R`, which equals `1 - TV(p, q)` where `TV` is the total variation distance.

## Complexity Analysis
- **Accept probability:** `O(1)` per draft token, `O(K)` per block.
- **Residual distribution:** `O(V)` time and `O(V)` space, computed only if a rejection occurs.
- **Sequence verification:** `O(K)` in the best case (all `K` tokens accepted plus one `O(V)` bonus sample) and `O(V)` at the single rejection point.

Because the target model runs one parallel forward pass for `K + 1` positions instead of `K + 1` sequential passes, expected speedup grows rapidly whenever `alpha` is high and draft latency is small relative to target latency.

## Edge Cases
- **Zero draft probability:** If `q(x) == 0` and `p(x) > 0`, dividing `p / q` produces `inf`, which conceptually means acceptance probability `1.0`. Handling `q == 0` explicitly avoids `inf` and `NaN` (when `0 / 0`).
- **Identical distributions (`p == q`):** Every token has acceptance probability `1.0`, so rejection never happens in theory. Still, floating-point rounding in `u_accept` or direct calls to `residual_distribution(p, p)` produce zero residual mass; returning normalized `p_target` prevents division by zero.
- **Inverse-CDF boundary:** When `u` is very close to `1.0`, `np.searchsorted(np.cumsum(probs), u, side="right")` can return `V` due to floating-point drift in `cumsum[-1]`. Always clamp the sampled index to `V - 1`.
- **Bonus token:** If all `K` draft tokens are accepted, we do not waste the `(K + 1)`-th target logits already computed by the forward pass — we emit a bonus token from `target_probs[K]`, guaranteeing `1 <= len(emitted_tokens) <= K + 1` forward progress every step.

## Production Pitfalls
- **Resampling from `p_target` instead of the residual:** A common bug on rejection is falling back to `p_target`. That silently biases outputs toward tokens where both `p` and `q` are high and breaks exactness.
- **Applying temperature/top-p inconsistently:** Both `p_target` and `p_draft` must be normalized after the exact same sampling transforms (temperature, top-k, top-p); otherwise the acceptance ratio is computed on mismatched supports.
- **Ignoring KV-cache rollback:** When rejecting at position `i < K`, any cached draft/target KV states at positions `> i` must be truncated or overwritten before the next block begins.

## Alternative Formulation
The alternative solution computes `accept_probability` with `np.divide(..., out=..., where=...)` to avoid any intermediate division warnings and implements inverse-CDF sampling with an explicit cumulative loop in Python.
