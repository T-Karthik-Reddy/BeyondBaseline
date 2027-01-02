# Reproduce a Paper: Random Features

**The paper:** Ali Rahimi and Benjamin Recht, *Random Features for Large-Scale Kernel Machines*, NeurIPS 2007.

Kernel methods compare every pair of rows, which gets slow as data grows. The paper's idea is to turn each row `x` into a short vector `z(x)` of random cosines, so that `z(x) · z(y)` is close to the kernel `k(x, y)`. A plain linear model on `z(x)` can then stand in for the kernel model.

We use the kernel `k(x, y) = exp(-gamma * ||x - y||²)`. You will test three claims:

1. **From the paper:** the error of the approximation shrinks like `1 / sqrt(D)`, where `D` is the number of features.
2. **From the paper:** with enough features, a linear model predicts about as well as the exact kernel model.
3. **From a colleague:** "There are two ways to build the features, and they are equally accurate."

Write six functions in `reproduce.py`. Every `rng` is a NumPy `Generator`.

## 1. `fourier_features(X, n_features, gamma, rng, variant)`
Return an array of shape `(len(X), n_features)`. The random directions `w` come from a normal distribution with mean 0 and **variance `2 * gamma`** in each dimension.

- `"phase"`: draw `n_features` directions, and one offset `b` for each, uniform between 0 and 2π. The features are `sqrt(2 / n_features) * cos(w · x + b)`.
- `"paired"`: draw `n_features / 2` directions. Each gives two features, `sqrt(2 / n_features) * cos(w · x)` and `sqrt(2 / n_features) * sin(w · x)`. Column order does not matter, and `n_features` is always even.

## 2. `kernel_error(X, n_features, gamma, rng, variant)`
Return the root mean squared difference between `z(x) · z(y)` and `k(x, y)`, over all pairs of **different** rows.

## 3. `measure(score, sizes, seeds)`
`score(n_features, rng)` is any function that returns a number. For each size, call it once per seed with a fresh `np.random.default_rng(seed)`. Return one row per size:

```python
{"n_features": 64, "mean": 0.11, "se": 0.004}
```

`se` is the standard error: the sample standard deviation (divide by `n - 1`) over `sqrt(n)`.

## 4. `fit_rate(rows)`
If the error is `c * D^r`, then `log(error)` against `log(D)` is a straight line with slope `r`. Return the least-squares slope, using each row's `mean`.

## 5. `ridge_error(X, y, X_test, y_test, n_features, gamma, lam, rng)`
Build `"paired"` features for the training and test rows **with the same random directions**. Fit ridge regression without an intercept, which minimises `||Z w - y||² + lam * ||w||²`, and return the root mean squared error on the test rows.

## 6. `check_claims(phase, paired, model, exact_error)`
The first three arguments are rows from `measure`, smallest size first: the kernel error of each variant, and the test error of the linear model. Return a dictionary of `True` or `False`:

- `"rate"`: the slopes of **both** variants are between -0.6 and -0.4.
- `"model"`: at the largest size, the model's mean error is at most 5% above `exact_error`.
- `"same_accuracy"`: at **every** size, the two variants' means differ by at most `2 * sqrt(se_phase² + se_paired²)`.
