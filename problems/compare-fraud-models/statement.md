# Which Fraud Model Should Ship?

Your team has four fraud models and wants to ship one. Write the comparison in `compare.py`, then let it choose.

`models.py`, `metrics.py` and `data.py` are finished. Press **Run File** on `compare.py` to print your table.

## 1. `make_folds(users, n_folds, seed)`
Return a list of `(train_rows, test_rows)` index arrays.

- Every row is in exactly one test fold, and in the training part of all the others.
- A user's rows always stay together. The same user in both parts would leak.
- Shuffle the users with `seed`. The number of users per fold may differ by at most one.

## 2. `compare(makers, X, y, folds)`
`makers` maps a model name to a function that creates a new, untrained model. Return one row per model, in the same order:

```python
{"model": "logistic", "scores": [0.41, ...], "mean": 0.39, "std": 0.03, "ops": 14, "size_kb": 0.1}
```

- Train a **new** model for every fold, and use the same folds for every model.
- Standardize each feature with the mean and standard deviation of the **training rows only**. If a feature never changes, divide by 1.
- `scores` holds the average precision on each test fold. `mean` and `std` summarize it (`std` with `ddof=1`).
- `ops` and `size_kb` are the largest values over the folds. Read them from the model after training.
- Do not modify `X`.

## 3. `choose(rows, max_ops, max_size_kb, tolerance)`
Return the name of the model to ship, or `None` if no model fits the limits.

1. Keep the models within both limits. A value equal to the limit is allowed.
2. Find the best `mean` among those.
3. Of the models no more than `tolerance` below it, return the one with the fewest `ops`. If `ops` are equal, take the higher `mean`.
