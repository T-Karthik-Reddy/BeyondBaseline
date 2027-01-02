# Editorial: Imbalanced Classification, Stratification & Alert-Budget Calibration

On a 98:2 fraud stream, a model reporting 98.0% accuracy can still be operationally useless. This problem isolates three classic evaluation failures that mask zero recall offline and break queue capacity limits in production.

## Root Causes & Math

1. **The accuracy paradox (`accuracy-trap`, `threshold.py`)**: Accuracy weights errors equally: `Acc = (TP + TN) / N`. When positive prevalence `p = 0.02`, predicting negative on every transaction achieves `Acc = 0.98` with `Recall = 0`. The mutant picks `max(0.92, quantile(probs, 0.995))`, flagging under 0.5% of traffic and starving analysts of true fraud alerts.
2. **Unstratified sequential splitting (`unstratified-split`, `splitter.py`)**: Slicing `df.iloc[:n_train]`, `val`, and `test` without stratification breaks rare-class balance whenever records carry ordering, bursts, or drift. Even small absolute shifts in positive count cause large relative variance in validation precision and F1.
3. **Threshold tuning on training data (`train-threshold-fit`, `pipeline.py`)**: Selecting the decision threshold from `clf.predict_proba(X_train)` leaks in-sample optimism into the operating point. Training predictions are typically sharper than out-of-sample predictions, so the chosen threshold miscalibrates both `recall` and `alert_rate` on unseen traffic.

## Solution Walkthrough

- **`splitter.py`**: Perform two-stage stratified splitting with `train_test_split(..., stratify=...)`: first 60/40 (`train` vs `temp`), then 50/50 on `temp` (`val` vs `test`), yielding a 60/20/20 split where every partition preserves the ~2% fraud rate. Reset indices cleanly.
- **`threshold.py`**: Build a dense candidate grid combining uniform points in `[0.05, 0.99]` with upper-tail probability quantiles `[0.80, 0.995]`. Filter candidates strictly to `0 < mean(probs >= t) <= max_alert_rate`, then choose the threshold maximizing validation F1 (`2 · P · R / (P + R)`). Fallback to the `1 - max_alert_rate` quantile ensures the queue cap is always respected.
- **`pipeline.py`**: Fit `StandardScaler` and `LogisticRegression(class_weight="balanced")` strictly on `train_df`, generate `val_probs` on `val_df`, and call `threshold.select_threshold(y_val, val_probs, max_alert_rate=0.08)`. Evaluate on `test_df` exactly once.

## Complexity & Tradeoffs

Two-stage stratified splitting runs in `O(N)` time. Threshold scanning evaluates `C ≈ 249` candidates over `N_val` predictions (`O(C · N_val)`), which is negligible for tabular validation sets; for millions of rows, sorting probabilities once enables an exact `O(N_val log N_val)` prefix-sum sweep. Using `class_weight="balanced"` lifts minority recall at the expense of raw probability calibration, making validation threshold tuning under the alert-rate constraint essential.

## Edge Cases & Diagnostic Pitfalls

- If `max_alert_rate` is tight (0.08 here), high thresholds can return `TP = 0`; use `zero_division=0` for precision/recall/F1.
- A behavioral test catching `train-threshold-fit` checks that `chosen_t` matches tuning on `val_probs` rather than `train_probs` (or fails when validation labels are permuted).

## Production Lesson

Separate model fitting (`train`), operating-point selection (`val`), and final reporting (`test`). Always encode business capacity directly as an alert-rate constraint alongside recall and precision floors (`recall >= 0.72`, `precision >= 0.35`, `alert_rate <= 0.08`).
