# Wrong Metric on Imbalanced Fraud Data

A payment fraud detection pipeline reports **98.0% accuracy** in offline validation, yet fraud analysts report almost zero true fraud alerts reaching the review queue.

## Dual Scoring + Mid-Session Constraint Shift

### 1. Diagnosis — `test_diagnosis.py`
Implement `run_diagnosis()` in `test_diagnosis.py`:
- Must **pass** on the clean reference codebase.
- Must **raise `AssertionError`** on each of the 3 single-bug mutants:
  1. `accuracy-trap` (`threshold.py`): optimizes raw accuracy on a 98:2 imbalanced dataset, picking a threshold near `1.0` with ~0% recall.
  2. `unstratified-split` (`splitter.py`): slices without stratification, skewing fraud prevalence across train/val/test.
  3. `train-threshold-fit` (`pipeline.py`): tunes the decision threshold on `train_df` instead of `val_df`.

### 2. Patch — Fix All 3 Modules
- **`splitter.py`**: Perform stratified 60/20/20 (`train`, `val`, `test`) splitting preserving the ~2% fraud ratio in every split.
- **`threshold.py`**: Select the decision threshold using F1 / Precision-Recall trade-off rather than raw accuracy, respecting `max_alert_rate`.
- **`pipeline.py`**: Fit the classifier on `train_df` and tune the threshold strictly on `val_df`.

> **Constraint Shift #2 (Alert Queue Cap):** Once base checks pass, Fraud Ops enforces an **8% alert queue cap** (`alert_rate <= 0.08`) while requiring **`recall >= 0.72`** and **`precision >= 0.35`** on unseen holdout transactions!
