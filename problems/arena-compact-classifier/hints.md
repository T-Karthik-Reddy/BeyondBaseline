## Hint 1 — Conceptual
On imbalanced datasets (`~18%` positive class), default `predict()` uses a `0.5` probability threshold, which often hurts F1 and Recall severely.

## Hint 2 — Diagnostic
Inspect the starter baseline's Precision vs. Recall balance. Lowering the threshold (chosen on an internal validation split of `X_train`, never guessed!) boosts Recall and F1 for free with zero extra latency or model size.

## Hint 3 — Implementation
Standardize features inside a lightweight pipeline (`mean`/`std` vectors + `LogisticRegression` weights or polynomial interaction terms) — storing just `w, b, mean, std, threshold` takes **< 4 KB** and predicts in microseconds!
