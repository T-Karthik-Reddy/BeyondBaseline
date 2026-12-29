## Hint 1 — Conceptual
Population Stability Index (PSI) compares an actual distribution against a **fixed** baseline binning: `PSI = Σ_i (p_i - q_i) * ln(p_i / q_i)`. If you recompute quantile bin edges on the new batch, both histograms have ~10% per bin and PSI collapses toward zero!

## Hint 2 — Diagnostic
Check three invariants in `run_diagnosis()`:
1. Encode `["retail", "crypto_unknown", None]` — `"crypto_unknown"` and `None` must NOT map to index `0` (`"retail"`).
2. Fit `DriftMonitor` on `N(0, 1)` and score a shifted `N(4, 1)` batch with `NaN`s — PSI must be finite and `> 0.25`.
3. Feed a severely shifted batch to `RiskServingPipeline.predict_batch()` — `fallback_triggered` must be `True`.

## Hint 3 — Implementation
- Use `collections.OrderedDict` or `collections.deque(maxlen=self.max_state_size)` for bounded `state` in `encoder.py` and `serving.py` instead of appending every unseen category or raw batch row.
- Vectorize category encoding with a Python `dict` comprehension or `pandas.Series.map(...).fillna(unk_idx)` so streaming batches stay well below `2.5x` reference latency.
