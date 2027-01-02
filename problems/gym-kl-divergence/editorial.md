# Editorial: Entropy, Cross-Entropy & KL Divergence

## Intuition & Math

Three linked information-theoretic quantities measure uncertainty and distributional mismatch:

- **Entropy**: `H(p) = −∑ᵢ pᵢ ln(pᵢ)` — average surprise (in nats) of sampling from `p`.
- **Cross-Entropy**: `H(p, q) = −∑ᵢ pᵢ ln(qᵢ)` — average code length encoding samples from `p` under model `q`.
- **KL Divergence**: `D_KL(p ‖ q) = ∑ᵢ pᵢ ln(pᵢ / qᵢ)` — extra cost of using `q` instead of `p`.

By log rules, `D_KL(p ‖ q) = H(p, q) − H(p)`. Gibbs' inequality ensures `D_KL(p ‖ q) ≥ 0`, so minimizing cross-entropy over `q` is equivalent to minimizing KL divergence. Note that KL is asymmetric: `D_KL(p ‖ q) ≠ D_KL(q ‖ p)`.

## Algorithm Walkthrough

The reference casts `p` and `q` to `float64` and clips both into `[eps, 1.0]` as `ps` and `qs`, guaranteeing strictly positive log arguments. It then masks using the **unclipped** `p`:

```python
ent = float(-np.sum(np.where(p > 0, p * np.log(ps), 0.0)))
ce = float(-np.sum(np.where(p > 0, p * np.log(qs), 0.0)))
return {"entropy": ent, "cross_entropy": ce, "kl": ce - ent}
```

Masking with `p > 0` implements the convention `0 × ln(0) = 0`, so zero-probability events in `p` contribute nothing even where `q = 0`. Computing `kl = ce - ent` avoids an extra log and division.

## Complexity

For `N` outcomes:
- **Time**: `O(N)` vectorized passes for clipping, logarithms, masking, and sums.
- **Space**: `O(N)` for intermediate `float64` arrays.

## Edge Cases & Pitfalls

- **Eager evaluation in `np.where`**: NumPy computes both branches before selecting. Passing raw `p` into `np.log(p)` yields `0.0 * (-inf) = NaN` and warnings—clipping to `ps` first eliminates `-inf` entirely.
- **Dependency on `eps`**: True KL is `+∞` wherever `pᵢ > 0` and `qᵢ = 0`. Clipping `q` to `eps` caps that term at `pᵢ × ln(1 / eps) ≈ 27.6 × pᵢ` for `eps = 1e-12`, so results shift with `eps`.
- **Unnormalized inputs**: If `p` or `q` do not sum to `1`, `ce - ent` can turn negative.

## Production Lessons

In training loops, fuse `log_softmax` (via log-sum-exp) rather than chaining `softmax` then `log` to avoid underflow and cancellation. In drift monitoring, version and document `eps` smoothing so historical KL series stay comparable.
