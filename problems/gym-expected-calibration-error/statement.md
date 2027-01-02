# Calibration Metrics (Brier Score & ECE)

Implement `calibration_metrics(y_true, y_prob, n_bins=5)` returning `{"brier": float, "ece": float}`.

- `brier = mean((y_prob - y_true)^2)`.
- Partition `[0, 1]` into `n_bins` equal-width bins (a probability of exactly `1.0` goes in the last bin); sum `(bin_count / N) * |avg_conf_bin - avg_acc_bin|` across non-empty bins.
