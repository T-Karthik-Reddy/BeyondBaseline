## Hint 1: Conceptual
For squared error, the negative gradient is the residual. Each stump corrects what the current model still gets wrong.

## Hint 2: Diagnostic
Test a feature with many repeated values, such as `[0, 0, 1, 1]`. The only possible split is between 0 and 1. If you find a threshold of exactly 0 or 1, you are splitting equal values.

## Hint 3: Implementation
The total squared error is lowest where `sum_left² / n_left + sum_right² / n_right` is highest. Sort the rows by the feature, then get every `sum_left` at once with `np.cumsum(r_sorted)[:-1]`. Only allow positions where `x[i] < x[i + 1]`.
