## Hint 1 — Throughput & Memory
`17,280,000 / 86,400 = 200` average TPS. Multiply by `4×` for `peak_tps`. For RAM, `80,000,000 × 256 bytes` converts to `20.48 GB` (`19.07 GiB`).

## Hint 2 — Review Queue & False-Positive Cost
`0.05%` is `0.0005` as a decimal (`17,280,000 × 0.0005 = 8,640` alerts/day). Multiply `8,640` by `0.75` (false-positive share) and by `$4.00` for daily FP cost.

## Hint 3 — Drift vs. 50 ms Latency
Heavy deep/graph ensembles breach a `20 ms` model budget on CPU/RPC paths. Keep the inline path fast with a quantized/compact GBDT + segment-level threshold calibration, and offload heavy sequence/graph scoring to an asynchronous post-auth shadow tier.
