# Hints

1. **Wrong scaling direction in `scaling.py`**: Check whether `apply_temperature` returns `logits / T` or `logits * T`. At `T = 2.0`, logits of `2.0` should become `1.0`, not `4.0`.
2. **Missing validation in `validator.py`**: Test `T = 0.0`, `T = -1.5`, and `T = float("nan")`. All three should raise `ValueError`.
3. **Dropped top bin in `ece.py`**: For `n_bins = 10`, the last bin spans `[0.9, 1.0]`. A strict inequality `p < high` silently excludes every sample where `p == 1.0`.
