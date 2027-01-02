## Why random cosines work
For a direction `w` drawn from the right normal distribution, the average of `cos(w · (x - y))` is exactly `exp(-gamma * ||x - y||²)`. Each feature gives one noisy estimate of the kernel, and `z(x) · z(y)` averages many of them.

## Claim 1 holds: the error shrinks like 1 / sqrt(D)
This is how any average of independent samples behaves. The measured slopes land close to -0.5. In practice it means that **halving the error takes four times as many features**.

## Claim 2 holds: a linear model can replace the kernel
With 512 features the test error comes within a few percent of the exact kernel model on this data. Exact kernel regression on `n` rows solves an `n × n` system. The linear model solves a `D × D` one, which stays the same size as the data grows.

With only 150 training rows there is no speed gain here. The benefit comes when `n` is much larger than `D`.

## Claim 3 does not hold: the paired version is better
Write `k` for the true kernel value of two rows. The variance of the estimate is:

- paired: `(1 - k²)² / D`
- phase: `((1 - k²)² + 1) / (2D)`

The paired version is never worse, and the gap is largest for similar rows. When two rows are identical its error is exactly zero, while the random offset still adds noise. The paper presents both versions. Sutherland and Schneider compared them in *On the Error of Random Fourier Features* (UAI 2015), and found the paired one better for this kernel.

Both versions have the same **rate**, so their lines are parallel. That is why checking only the slope would have missed the difference.

## Habits worth keeping
- Write down what would count as "it holds" before you look at the results.
- Report the spread over seeds, not one run.
- Say what you tested. This is one small dataset and one kernel, so it supports the claims but does not prove them everywhere.
