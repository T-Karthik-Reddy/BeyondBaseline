# Production Covariate Drift & Schema Failure

A production transaction risk service passed offline validation, yet live telemetry uncovered three silent failures:
1. New merchant categories (`"crypto_exchange"`, `None`) silently collapse into index `0` (`"retail"`), corrupting model features.
2. The Population Stability Index (PSI) drift monitor reports near-zero drift (`< 0.02`) or `NaN` even when transaction amounts spike 4x and missingness jumps.
3. Under severe covariate shift, the serving pipeline keeps issuing overconfident predictions with `fallback_triggered = False`.

## Dual Scoring + Mid-Session Constraint Shift

### 1. Diagnosis — `test_diagnosis.py`
Implement `run_diagnosis()` in `test_diagnosis.py` (with zero required arguments):
- Must **pass** on the clean reference codebase.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `unseen-cat-zero` (`encoder.py`)
  2. `broken-psi-monitor` (`monitor.py`)
  3. `no-drift-fallback` (`serving.py`)

### 2. Patch — Fix All 3 Modules
- **`encoder.py`**: Map unknown/`None`/`NaN` categories to a dedicated `unk_idx` (e.g. `len(known_categories)`), never index `0`. Keep `self.state` strictly bounded (`len(self.state) <= max_state_size`, default `64`).
- **`monitor.py`**: Compute fixed quantile bin edges once during `fit(expected)` and reuse those **same reference edges** in `compute_psi(actual)` with epsilon smoothing (`>= 1e-6`) and an explicit missingness (`NaN`) bucket.
- **`serving.py`**: Monitor PSI across numeric features in `predict_batch(df)`. When `max_psi > self.psi_threshold`, set `fallback_triggered = True`, clip extreme numeric values to reference `[p01, p99]` bounds, and apply conservative review routing (`decision_threshold = 0.30`). Keep `self.state` bounded (`len(self.state) <= max_state_size`, no full-history buffering).

> **Note (Constraint Shift #3):** After passing the base checks, a **Streaming Transform Cap** triggers verifying `len(encoder.state) <= 64`, `len(pipeline.state) <= 64`, and streaming batch latency `<= 2.5x` reference latency!
