# Editorial: Covariate Drift, OOV Collisions & Streaming State Bounds

Production ML pipelines degrade silently when schema assumptions and monitoring invariants break:

1. **OOV-to-zero collision (`encoder.py`)**: Falling back to `0` when a category is unseen mixes high-risk unknown tokens with whatever valid category happened to be sorted/indexed first (`"retail"`). Always reserve a dedicated `unk_idx = len(known_categories)` and normalize `None`/`NaN` before lookup.
2. **Broken PSI monitor (`monitor.py`)**: Computing quantile edges independently on the target batch destroys shift sensitivity because each quantile bin still contains ~`1/B` of the sample. Reference edges must be frozen during `fit()`, smoothed with `eps` to prevent `0/0` divisions, and paired with an explicit `NaN` bucket.
3. **Missing drift fallback (`serving.py`)**: Drift monitors only protect production if connected to an automated circuit breaker: clamping out-of-distribution numeric spikes to reference `[p01, p99]` bounds and lowering the review threshold (or escalating to human review) when `max_psi > psi_threshold`.
4. **Streaming Transform Cap (Constraint Shift #3)**: Naively recording every unseen string into an unbounded vocab dict or storing full historical feature batches in memory causes O(N) memory growth and latency degradation under high-cardinality streaming traffic. Use a fixed-capacity LRU/deque (`<= 64` entries) and vectorized lookups.
