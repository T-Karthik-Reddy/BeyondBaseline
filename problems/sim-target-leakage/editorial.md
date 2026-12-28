# Editorial: Hunting Silent Leakage

Why do AI-generated pipelines often look brilliant offline and fail online?
1. **Target leakage (`features.py`)**: Columns created *after* the event (`resolution_refund_flag`) carry near-perfect correlation with `churned` offline, yet are unavailable at prediction time.
2. **Entity overlap (`splitter.py`)**: Multi-event customer logs contain multiple rows per `user_id`. A naive row shuffle puts historical snapshots of the same user in both train and test, turning generalization into memorization.
3. **Preprocessing leakage (`pipeline.py`)**: Calling `fit_transform` on the full matrix before splitting lets test-set mean and variance leak into training features. Perturbing a held-out row is a powerful **black-box behavioral test** for preprocessing leakage!
