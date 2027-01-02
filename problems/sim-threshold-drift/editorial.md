# Editorial: The Base-Rate Mirage

## Root Causes

Three classic classification-decisioning bugs compound to degrade deployed accuracy and crash threshold sweeps:

1. **Ignoring base-rate shift (`prior.py`)**: `adjust_threshold_for_prior` returned `base_threshold` unchanged regardless of `train_prior` and `deploy_prior`. When class prevalence shifts between training and production (for example, training on balanced `0.5` data and deploying on `0.8` or `0.05` traffic), a static threshold produces heavily miscalibrated false-positive and false-negative rates.
2. **Unsafe metric denominators (`metrics.py`)**: `precision_recall_f1` divided `tp / (tp + fp)`, `tp / (tp + fn)`, and `2 * precision * recall / (precision + recall)` directly. Any threshold high enough to predict zero positives (`tp + fp == 0`) crashes the sweep with `ZeroDivisionError`.
3. **Tuning on training labels (`selector.py`)**: `select_best_threshold` evaluated candidate thresholds on `train_scores` and `train_labels` instead of `val_scores` and `val_labels`. Because the model has already seen the training examples, its score separation on train is optimistically biased and produces a threshold that generalizes poorly to unseen data.

## Mathematical Intuition

Under label shift (`P_deploy(x | y) = P_train(x | y)` while `P_deploy(y) != P_train(y)`), Bayes' rule transforms log-odds additively:

`logit(P_deploy(y=1 | x)) = logit(P_train(y=1 | x)) + logit(p_deploy) - logit(p_train)`

To enforce a decision rule `P_deploy(y=1 | x) >= t_base` using the model's unadjusted score `P_train(y=1 | x)`, the equivalent threshold `t_adj` satisfies:

`logit(t_adj) = logit(t_base) + logit(p_train) - logit(p_deploy)`

Equivalently in odds form:

`odds(t_adj) = odds(t_base) * (odds(p_train) / odds(p_deploy))`

When `p_deploy > p_train`, positives are more common in deployment, so `t_adj < t_base` lowers the raw score cutoff and captures more positives. When `p_deploy < p_train`, `t_adj > t_base` raises the cutoff to avoid flooding downstream queues with false positives.

## Production Failure Signature

In production, these bugs produce a clear pattern:

- Alert volume explodes when deploying a balanced-trained fraud model onto low-prevalence traffic (static threshold ignores prior shift).
- Automated threshold search jobs crash mid-sweep on the highest candidate thresholds (`ZeroDivisionError` when no positives are predicted).
- Selected thresholds yield noticeably lower validation F1 than reported during hyperparameter search (tuning on training predictions).

## Complexity

Computing `precision_recall_f1` takes `O(N)` time and `O(1)` extra space. Evaluating `C` candidate thresholds takes `O(C * N)` time (or `O(N log N)` by sorting validation scores once and sweeping cumulative counts). The Bayes log-odds adjustment is `O(1)`.

## Prevention

- Always separate model fitting, threshold tuning, and final test evaluation onto disjoint splits (`train`, `val`, `test`).
- Unit-test `precision_recall_f1` on degenerate edge cases: all-zero predictions, all-zero ground truth, and empty arrays.
- Whenever training data is resampled (oversampled, undersampled, or class-weighted), explicitly apply and unit-test the Bayes log-odds correction against the true deployment base rate.
- Monitor realized positive prediction rate and precision on live traffic slices to catch prior drift early.
