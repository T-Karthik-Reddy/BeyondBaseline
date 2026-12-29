## Hint 1 — Conceptual
Because `m` and `v` start at zero, early estimates are biased toward `0`. Dividing by `1 - beta1 ** t` and `1 - beta2 ** t` removes this initialization bias cleanly.

## Hint 2 — Diagnostic
Check that `t` is incremented **before** computing `1 - beta1 ** t`. At `t = 0`, dividing by `1 - beta1 ** 0 = 0` causes division-by-zero NaNs!

## Hint 3 — Implementation
Initialize `self.m = np.zeros_like(params, dtype=np.float64)` and `self.v = np.zeros_like(params, dtype=np.float64)` lazily on the first `step()` call.
