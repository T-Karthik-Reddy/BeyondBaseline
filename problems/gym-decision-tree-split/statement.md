# Decision Tree Best Split (Gini)

Implement the core splitting primitives of a CART classification tree using **NumPy** only:

1. `gini_impurity(y: np.ndarray) -> float`
   - Computes `1 - Σ_c p_c²` where `p_c` is the fraction of samples in class `c`.
   - Returns `0.0` for an empty array or a pure node.
2. `find_best_split(X: np.ndarray, y: np.ndarray) -> tuple[int, float, float]`
   - Evaluates candidate splits `X[:, j] <= threshold` across all features `j`.
   - For each feature, test **midpoints** between consecutive unique sorted values.
   - Maximize **weighted Gini gain**:
     ```text
     gain = gini(y) - (n_left / n) * gini(y_left) - (n_right / n) * gini(y_right)
     ```
   - Returns `(best_feature_idx, best_threshold, best_gain)`.
   - If no split improves impurity (e.g., pure node or constant features), return `(-1, 0.0, 0.0)`.
