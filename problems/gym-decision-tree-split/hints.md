## Hint 1 — Conceptual
A pure node `[1, 1, 1]` has Gini `0.0`. A balanced binary node `[0, 0, 1, 1]` has the maximum binary Gini `0.5`.

## Hint 2 — Diagnostic
Watch out for duplicate feature values: compute `uniq = np.unique(X[:, j])` and candidate thresholds `0.5 * (uniq[:-1] + uniq[1:])` so you never split identically valued samples arbitrarily.

## Hint 3 — Implementation
Skip any split where `n_left == 0` or `n_right == 0`. Use `np.bincount(y.astype(int))` for fast class counts.
