# Time-Based Leakage & Future Peeking

An AI-generated time-series pipeline predicts next-hour operational demand spikes (`spike_next_hour`). Offline evaluation boasts **0.99 ROC-AUC**, yet live deployment performs barely above random guessing on sudden spikes.

## Your Mission

Audit the 5-file workspace (`data_gen.py`, `features.py`, `splitter.py`, `pipeline.py`, `test_diagnosis.py`) and fix all 3 temporal leakage defects.

### 1. Diagnosis — `test_diagnosis.py`
Implement `run_diagnosis()` in `test_diagnosis.py`:
- Must **pass** on the clean, strictly causal reference codebase.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `random-split` (`splitter.py`): shuffles timestamps across train and test instead of splitting chronologically.
  2. `centered-rolling` (`features.py`): uses `rolling(..., center=True)`, peeking at future steps.
  3. `future-lag` (`features.py`): uses a negative `shift(-1)`, leaking next-step demand into current features.

### 2. Patch — Fix All 3 Leakage Sources
- **`splitter.py`**: Sort by `timestamp` and perform a strict chronological split (`train_df["timestamp"].max() < test_df["timestamp"].min()`).
- **`features.py`**: Build strictly causal lag (`shift(1)`, `shift(2)`) and causal rolling features (`center=False`), using only present/past values for missing initial rows (never `.bfill()`).
- **`pipeline.py`**: Keep chronological evaluation and fit preprocessing strictly on the training split.
