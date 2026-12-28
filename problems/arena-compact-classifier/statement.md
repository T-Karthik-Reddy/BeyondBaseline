# Compact High-F1 Classifier (Pareto Arena)

**AI Policy: 100% AI-Allowed.** Getting a decent baseline takes minutes; pushing into the **Gold Pareto tier** requires real feature engineering, threshold tuning, calibration, and compact model selection.

## Interface
Implement `train_and_predict(X_train, y_train, X_test)` in `model.py`, returning a dict:
```python
{
  "preds": np.ndarray,      # binary 0/1 predictions for X_test
  "probs": np.ndarray,      # optional probability scores (float in [0,1])
  "model_bytes": int,       # serialized model size in bytes (e.g. len(pickle.dumps(model)))
}
```
> Keep `model_bytes` honest (we also verify it is a positive integer matching your serialized model artifacts). Inference latency is measured **relative to the reference model** run in the same browser/machine session.

## Multi-Objective Targets

| Metric | Starter Baseline | Pass Threshold | Gold Tier |
|---|---:|---:|---:|
| **F1 Score** | ~0.73 | `>= 0.81` | `>= 0.86` |
| **Recall** | ~0.62 | `>= 0.78` | `>= 0.84` |
| **Model Size** | small | `<= 250 KB` | `<= 25 KB` |
| **Latency Ratio** (vs ref) | ~1.0x | `<= 4.0x` | `<= 1.5x` |
