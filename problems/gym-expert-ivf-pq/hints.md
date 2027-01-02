## Hint 1: Conceptual
Why is it called *asymmetric*? The database vectors are compressed (quantized to centroid indices), while the query stays uncompressed (`float64`). Keeping the query unquantized eliminates query quantization error at negligible cost because we compute the `(m, k)` lookup table only once per query.

## Hint 2: Diagnostic
If `pq_asymmetric_distances` disagrees with the squared L2 distance to the reconstructed vectors, check whether you took `sqrt` inside the lookup table. Squared L2 distances are additive across subspaces; unsquared L2 distances are not.

## Hint 3: Implementation
In `pq_asymmetric_distances`, once you have `lut` of shape `(m, k)`:
```python
codes_idx = np.asarray(codes, dtype=np.intp)
sub_idx = np.arange(m, dtype=np.intp)[None, :]
dists = lut[sub_idx, codes_idx].sum(axis=1)
```
This vectorizes all `N` database lookups without Python loops and works cleanly in 32-bit Pyodide.
