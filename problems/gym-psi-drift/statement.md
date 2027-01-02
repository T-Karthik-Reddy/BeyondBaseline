# Population Stability Index (PSI) Drift Detector

Implement `compute_psi(expected, actual, n_bins=10, eps=1e-6)` using quantile bin edges from `expected`:
- Values outside the range of `expected` go in the first or last bin.
- Compute bin proportions `e_i` and `a_i` for each bin (clip proportions by `eps` to avoid divide-by-zero / `log(0)`).
- Return `sum((a_i - e_i) * log(a_i / e_i))`.
