# Compact High-F1 Classifier (Pareto Arena)

**AI Policy: 100% AI-Allowed.** Getting a decent baseline takes minutes; pushing into the **Gold Pareto tier** requires real feature engineering, threshold tuning, calibration, and compact model selection.

## Interface
Implement `train_and_predict(X_train, y_train, X_test)` in `model.py`, returning a dict:
```python
{
  "preds": np.ndarray,      # binary 0/1 predictions for X_test
  "probs": np.ndarray,      # optional probability scores (float in [0,1])
  "artifact": dict,         # plain dict of arrays/scalars measured directly by the grader
  "model_bytes": int,       # optional self-reported byte count (grader takes max of measured vs reported)
}
```
> **Client-side honesty note:** Inference latency is timed in **JavaScript** outside Python (so monkeypatching `time.perf_counter` has no effect) and measured relative to the reference model in the same session. Because this is a zero-cost browser app, hidden tests live in the client bundle — Arena scores are for personal practice, not third-party proof.

## Multi-Objective Targets

| Metric | Starter Baseline | Pass Threshold | Gold Tier |
|---|---:|---:|---:|
| **F1 Score** | ~0.255 | `>= 0.81` | `>= 0.86` |
| **Recall** | ~0.157 | `>= 0.78` | `>= 0.84` |
| **Model Size** | ~0.75 KB | `<= 250 KB` | `<= 25 KB` |
| **Latency Ratio** (vs ref) | measured | `<= 4.0x` | `<= 1.5x` |
