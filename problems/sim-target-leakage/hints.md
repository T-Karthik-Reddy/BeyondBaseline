## Hint 1 — Conceptual
Check every stage where information from the test set or future outcomes can travel backwards into training features: feature selection, train/test partitioning, and preprocessing transformers.

## Hint 2 — Diagnostic
Inspect `features.py` for columns whose names/distributions mirror post-churn events (`refund` / `cancellation`). Inspect `splitter.py` for `user_id` intersection between train and test DataFrames. Inspect `pipeline.py` for `scaler.fit_transform(X)` before splitting.

## Hint 3 — Implementation
To catch the scaler-before-split bug in `test_diagnosis.py`, compare the returned `scaler_mean` from `fit_and_evaluate(df)` against the true mean computed on `train_df` alone — or perturb a test-row feature by `+1000` and verify training-set scaled values and model predictions on unchanged rows do not shift!
