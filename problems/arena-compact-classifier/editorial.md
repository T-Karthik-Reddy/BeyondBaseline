# Editorial: Pushing the Pareto Frontier

## Core Intuition
On compact, non-linear, imbalanced classification problems, brute-force capacity is usually the wrong lever. A 300-tree `RandomForest` stores thousands of split nodes, blowing through the 25 KB Gold size limit and turning inference into slow Python tree walks. What actually moves the Pareto frontier is matching the **representation** and **decision rule** to the geometry and metric of the task.

Two decoupled choices drive F1 and recall here:
1. **Low-dimensional non-linear basis:** Standardizing features and expanding them to degree 2 (`PolynomialFeatures(degree=2, include_bias=False)`) adds pairwise interactions and squared terms `x_i²`, capturing curved and radial boundaries with a linear classifier.
2. **Metric-aligned thresholding:** Because `F1 = 2 × Precision × Recall / (Precision + Recall)` depends on class imbalance and calibration, the default probability cutoff of 0.50 is rarely optimal. With `class_weight="balanced"`, probabilities are shifted toward the minority class, so tuning the threshold directly on out-of-fold (OOF) probabilities maximizes F1 without leaking test data.

## Exact Solution Walkthrough
The reference pipeline in `solutions/reference.py` is deliberately minimal:
1. Fit `StandardScaler` and degree-2 `PolynomialFeatures` on `X_train`.
2. Run 4-fold `StratifiedKFold` cross-validation with L2-regularized `LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)` to collect leak-free OOF probabilities.
3. Sweep 51 thresholds from `0.25` to `0.75` and pick `best_thr` maximizing OOF F1.
4. Refit `LogisticRegression` on the full training set, score `X_test`, and threshold at `best_thr`.
5. Serialize only `mean`, `scale`, `coef`, `intercept`, and `threshold` in `float32` — no Python estimator wrapper overhead.

The alternative solution (`solutions/alternative.py`) uses regularized `QuadraticDiscriminantAnalysis(reg_param=0.02)`, a generative model whose Gaussian class covariances naturally induce a quadratic boundary while sweeping thresholds on `[0.15, 0.65]` with a recall bias (`min(best_thr, 0.30)`).

## Tradeoffs & Complexity
For `d` input features, degree-2 expansion creates `p = d + d(d+1)/2` terms (`O(d²)`). Inference is a single dense dot product `O(N × p)` and storage is `O(p)` `float32` scalars — typically under 5 KB (well below the 25 KB Gold cap) and faster than the 1.5x latency ratio target. By contrast, QDA stores two covariance factorizations (`means`, `rotations`, `scalings`), scaling as `O(C × d²)` bytes.

## Edge Cases & Failure Modes
- **Threshold overfitting:** Tuning the threshold on in-sample training probabilities biases F1 upward and degrades recall on test data; always use stratified OOF predictions.
- **Unscaled polynomials:** Without `StandardScaler`, squared terms explode for large-magnitude features and distort L2 regularization.
- **Inflated artifacts:** Pickling full scikit-learn objects carries version metadata and unused attributes; exporting raw `float32` arrays keeps `model_bytes` honest and tiny.

## Production Lessons
Feature crosses plus a calibrated linear model remain one of the highest-leverage baselines in production ML. They deploy anywhere as a handful of floating-point operations, audit cleanly, and force any heavier replacement to earn its memory and latency budget on the same Pareto curve.
