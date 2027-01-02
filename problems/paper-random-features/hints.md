## Hint 1
`rng.normal(0, s, ...)` takes a standard deviation, not a variance. Here `s = sqrt(2 * gamma)`.
## Hint 2
Two calls to `fourier_features` draw different directions, so the features would not match. In `ridge_error`, stack the training and test rows, build the features once, and split them again.
## Hint 3
`np.triu_indices(n, k=1)` picks every pair of different rows once. Pairs of a row with itself would flatter the paired version, because its diagonal is always exactly 1.
