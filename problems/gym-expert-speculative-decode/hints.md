## Hint 1: Conceptual
For every token `x`, a draft sample is accepted with probability `min(1, p(x) / q(x))`. Multiplying by the proposal probability `q(x)` gives `min(q(x), p(x))`. The missing probability mass is exactly `sum_x max(0, p(x) - q(x))`, which is why drawing from the normalized residual restores `p(x)` identically.

## Hint 2: Diagnostic
If your simulated marginal distribution has slightly too much weight on high-probability tokens and not enough on tokens where `p(x) > q(x)`, check that on rejection you sample from `normalize(max(0, p - q))` rather than `p` itself.

## Hint 3: Implementation
To sample deterministically from a discrete distribution `probs` using `u` in `[0, 1)`:
```python
idx = int(np.searchsorted(np.cumsum(probs), u, side="right"))
return min(idx, len(probs) - 1)
```
Make sure `emitted_tokens` is a list of plain Python `int`s and `num_accepted` is a plain Python `int`.
