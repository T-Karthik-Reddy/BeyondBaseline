# Which Parts Really Matter?

> **The paper's claim:** "Our classifier combines a hidden layer, input scaling, a ridge penalty, training noise and label smoothing. All five parts are essential."

The paper was made up for this exercise, but the model is real and is in `recipe.py`. The paper shows one run with one seed. You will test the claim properly, with an **ablation study**: switch parts off and measure what is lost.

`run(parts, seed)` trains the model with only the given parts switched on, and returns its accuracy. Your functions must work with **any** `run` function and any list of parts.

The **cost** of removing something is the accuracy of the full model minus the accuracy without it, **for the same seed**. A positive cost means the part was helping.

Write four functions in `ablation.py`.

## 1. `paired_interval(differences)`
Return `(mean, low, high)`: the mean and its 95% confidence interval, which is `mean ± t * sd / sqrt(n)`.

- `sd` is the sample standard deviation (divide by `n - 1`).
- `t` is `t95(n - 1)` from `stats.py`.

## 2. `leave_one_out(run, parts, seeds)`
Remove one part at a time. Return one row per part, in the same order:

```python
{"part": "scale", "cost": 0.21, "low": 0.19, "high": 0.23, "verdict": "needed"}
```

`verdict` is `"needed"` if the whole interval is above 0, `"harmful"` if it is all below 0, and `"unclear"` otherwise.

## 3. `backups(run, parts, seeds, min_extra=0.02)`
Two parts can do the same job, so that losing one is fine but losing both is not. For each pair, work out for every seed:

`extra = cost of removing both - cost of removing a - cost of removing b`

Return the pairs whose interval for `extra` lies entirely above `min_extra`, as a list of `(a, b)` tuples. Keep the order of `parts`, both inside a pair and between pairs.

## 4. `smallest_version(run, parts, seeds, max_cost=0.01)`
Look at **every** subset of the parts, including none and all of them. Return the one with the fewest parts whose mean cost is at most `max_cost`, as a list in the order of `parts`. If several have the same number of parts, take the one with the lowest mean cost.

Training takes time, so avoid running the same version and seed twice within a function.
