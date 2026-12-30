# Gradient Boosting from Stumps

Build a small version of the idea behind XGBoost and LightGBM, for regression with squared error. Use **NumPy** only.

## `fit_stump(X, r)`
Find the single split that gives the lowest total squared error on the targets `r`. Return `(feature, threshold, left_value, right_value)`.
- Rows with `X[:, feature] <= threshold` go left. Each side predicts the mean of its targets.
- The threshold is the midpoint between two **neighbouring distinct** values of the feature.
- If two splits are equally good, take the lower feature index, then the smaller threshold.
- If every feature is constant, return `(0, inf, mean, mean)`, where `mean` is the mean of `r`.

## `fit_boosting(X, y, n_rounds, lr)`
1. Start from the mean of `y`.
2. In each round, fit a stump to the residuals (`y` minus the current prediction) and add `lr` times its output to the prediction.

Return the model in any form you like.

## `predict(model, X)`
Return predictions with shape `(n,)` for new rows.

## Limits
The largest test has 1,500 rows, 8 features and 60 rounds. Computing every split's error from scratch is too slow. Sort once per feature and use running sums.
