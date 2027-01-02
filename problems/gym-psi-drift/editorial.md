# Editorial: Population Stability Index (PSI) Drift Detector

## Intuition & Math

Population Stability Index (PSI) quantifies distribution shift between a reference (`expected`) baseline and a production (`actual`) window. It is the **symmetrized KL divergence** (Jeffreys divergence) over binned proportions:

`PSI = ∑ᵢ (aᵢ − eᵢ) × ln(aᵢ / eᵢ) = D_KL(a ‖ e) + D_KL(e ‖ a)`.

Because `(aᵢ − eᵢ)` and `ln(aᵢ / eᵢ)` always have the same sign, every bin contributes non-negatively, and `PSI = 0` exactly when histograms match. Unlike mean/variance checks, PSI catches tail shifts and multimodal splits even at constant mean. Rules of thumb: `< 0.1` negligible, `0.1–0.2` moderate shift, `≥ 0.2` significant drift.

## Algorithm Walkthrough

The reference derives `n_bins + 1` quantile edges from `expected`:

```python
edges = np.quantile(expected, np.linspace(0.0, 1.0, n_bins + 1))
edges[0] = -np.inf
edges[-1] = np.inf
```

Quantile edges keep reference bins roughly equal-mass (`≈ 1 / n_bins`), maximizing sensitivity in dense regions. Setting outer edges to `-np.inf` and `np.inf` ensures out-of-range production values land in the first or last bin instead of being dropped.

Both populations are counted via `np.histogram` against the **same** `edges`, divided by their sample counts (`len(expected)`, `len(actual)`), clipped to `[eps, 1.0]` to avoid division by zero or `log(0)`, and combined as `np.sum((a_pct - e_pct) * np.log(a_pct / e_pct))`.

## Complexity

Let `N_e = len(expected)`, `N_a = len(actual)`, and `B = n_bins`.
- **Time**: `O(N_e log N_e)` (or `O(N_e)` selection) for quantiles, plus `O((N_e + N_a) log B)` for histogram binning.
- **Space**: `O(N_e + N_a + B)` worst case (`O(B)` when edges are precomputed and streamed).

## Edge Cases & Pitfalls

- **Tied quantiles**: Zero-inflated features collapse multiple edges onto `0.0`, producing empty zero-width bins that clip to `eps` and inflate PSI. Calling `np.unique(edges)` avoids artificial empty bins.
- **Missing `±inf` edges**: Without them, sudden outliers vanish from `actual` counts, dangerously underreporting drift.
- **Small `N_a`**: Sampling variance alone raises PSI on tiny windows.

## Production Lessons

Persist reference `edges` and `e_pct` at training time rather than recomputing on rolling baselines. Monitor PSI alongside sample volume and missingness, and calibrate alert thresholds per feature against historical degradation rather than trusting `0.2` blindly.
