## Hint 1 — Conceptual
On a 98:2 dataset, predicting `0` for every row achieves 98% accuracy and 0% recall. Never optimize accuracy for rare-event detection; optimize F1 or Recall@Precision within your operational alert budget.

## Hint 2 — Diagnostic
Check three invariants in `test_diagnosis.py`:
1. Each split's fraud rate must stay within `0.005` of the full dataset's fraud rate.
2. `select_threshold` on realistic validation probabilities must return a threshold that gives `recall >= 0.70` and `alert_rate <= 0.08`.
3. Shifting `val_df` risk features in `train_and_tune(train_df, val_df)` must change the returned threshold (if it stays identical, threshold was fit on `train_df`!).

## Hint 3 — Implementation
Use `train_test_split(..., stratify=...)` in `splitter.py`, `LogisticRegression(class_weight="balanced")` in `pipeline.py`, and sweep candidate thresholds on `val_probs` filtering to `np.mean(val_probs >= t) <= max_alert_rate` before maximizing F1 in `threshold.py`.
