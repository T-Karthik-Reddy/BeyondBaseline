## Hint 1
Use `np.quantile(expected, np.linspace(0, 1, n_bins + 1))` and set outermost edges to `-np.inf` / `np.inf` so out-of-range production values fall into the end bins.
