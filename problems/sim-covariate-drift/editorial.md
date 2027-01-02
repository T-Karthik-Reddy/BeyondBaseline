# Editorial: Covariate Drift, OOV Collisions, and Bounded Streaming State

## Three Silent Failures in Production Serving

Offline validation rarely exposes schema evolution or distribution shift because train and test share the same categories and feature ranges. Live traffic broke this pipeline in three distinct ways:

1. **OOV-to-zero collision (`unseen-cat-zero`, `encoder.py`):** Falling back to index `0` for unknown or missing merchant categories silently conflates novel high-risk values like `"crypto_exchange"` or `None` with `"retail"`. The model receives valid-looking one-hot inputs with completely corrupted semantics.
2. **Broken PSI monitor (`broken-psi-monitor`, `monitor.py`):** Recomputing quantile bin edges independently on each incoming batch defeats Population Stability Index (PSI) sensitivity. Even when transaction amounts jump 4x, each quantile bin still captures roughly `1 / B` of the batch, driving PSI toward zero. Missingness (`NaN`) spikes are also invisible if non-finite values are dropped before binning.
3. **Missing drift fallback (`no-drift-fallback`, `serving.py`):** Computing PSI without wiring it to a serving circuit breaker leaves the model issuing overconfident predictions with `fallback_triggered = False` under severe shift.

## Exact Solution Walkthrough

- **`encoder.py`:** `OnlineCategoryEncoder` reserves a dedicated `unk_idx = len(self.mapping)` (`num_classes = len(self.mapping) + 1`). `None`, `float NaN`, and `pd.isna(val)` normalize to `"__MISSING__"` and map to `unk_idx`, as does any unseen string. OOV counts are tracked in an `OrderedDict` LRU capped at `max_state_size` (default `64`), evicting the oldest entry via `popitem(last=False)`.
- **`monitor.py`:** `DriftMonitor.fit` computes inner quantile edges once on finite reference values, wraps them with `[-inf, ..., +inf]`, appends an explicit `NaN` count bucket, and applies epsilon smoothing (`eps >= 1e-6`):

```text
p_i = (count_i + eps) / (total + eps * K)
PSI = sum_i (act_i - ref_i) * ln(act_i / ref_i)
```

`compute_psi` reuses those **frozen** reference `bin_edges` and clamps tiny floating-point negatives with `max(0.0, psi)`.
- **`serving.py`:** `RiskServingPipeline.predict_batch` evaluates PSI per numeric feature. When `max_psi > self.psi_threshold`, it sets `fallback_triggered = True`, clips numeric features to reference `[p01, p99]` bounds (`clip_bounds=True`) before scaling, and lowers `decision_threshold` from `0.50` to `0.30` for conservative review routing. Batch telemetry is stored in a bounded `deque(maxlen=self.max_state_size)`.

## Complexity, Constraint Shift, and Tradeoffs

Under Constraint Shift #3 (Streaming Transform Cap), keeping an unbounded vocabulary dict or buffering full historical batches causes `O(N)` memory growth and latency spikes under high-cardinality streams. Bounding both `encoder.state` (`OrderedDict` LRU) and `pipeline.state` (`deque`) guarantees `O(max_state_size)` memory (`<= 64` entries) and steady per-batch latency.

## Production Lessons

- Always freeze drift reference bins at training time and track missingness explicitly as its own bucket.
- Never treat a drift alert as log-only: pair detection with bounded input clipping, conservative thresholds, or human-review escalation.
- Bound every online counter and telemetry ring buffer so attackers or high-cardinality IDs cannot exhaust serving memory.
