# Entropy, Cross-Entropy & KL Divergence

Implement `info_metrics(p, q, eps=1e-12)` returning a dict with keys:
- `entropy`: `-sum(p * log(p))`
- `cross_entropy`: `-sum(p * log(q))`
- `kl`: `sum(p * log(p / q))`

Clip probabilities safely (and renormalize or avoid `0 * log(0)` NaNs) so exact zeros in `p` or `q` never crash. A zero in `p` adds nothing, and a zero in `q` counts as `eps`.
