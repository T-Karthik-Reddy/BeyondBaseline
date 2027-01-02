# Editorial: Product Quantization (PQ) & Asymmetric Distance Lookup

Product Quantization (PQ) compresses `D`-dimensional embedding vectors by factoring the vector space into the Cartesian product of `m` orthogonal subspaces of dimension `d_sub = D / m`. Each subspace is quantized independently with a `k`-entry codebook (typically `k = 256` so each code fits in a single byte `uint8`).

## Why ADC Works: Additivity of Squared L2
For any query `q` and database vector `x` reconstructed from its subspace centroids `c_j(x)`:

```text
||q - x_hat||_2^2 = sum_{j=0}^{m-1} ||q_j - c_j(x)||_2^2
```

Because squared Euclidean distance decomposes additively across disjoint coordinate slices, we compute the lookup table `lut[j, c] = ||q_j - codebook[j, c]||_2^2` of size `m * k` **once** per query. Scoring every database vector then reduces to `m` table lookups and `m - 1` scalar additions — no floating-point multiplications over `D` dimensions and no decompression of the database vectors.

With `D = 128` `float32` dimensions (512 bytes), PQ with `m = 16, k = 256` stores each vector in just 16 bytes — a 32x memory reduction.

## Complexity Analysis
Let `N` be the number of database vectors, `D` the dimension, `m` the number of subspaces, `k` the centroids per subspace, and `I` the k-means iterations.
- **Training (`fit_pq`):** `O(I * N * k * D)` across all `m` subspaces (`d_sub * m = D`), typically trained on a representative subsample.
- **Encoding (`pq_encode`):** `O(N * k * D)` once at index build time.
- **Query (`pq_asymmetric_distances`):** `O(k * D)` to build the lookup table plus `O(N * m)` integer-indexed additions to score all `N` vectors. (In IVF-PQ, an inverted file coarse quantizer first narrows the scan to a small fraction of `N`.)
- **Storage:** `O(N * m)` bytes for codes plus `O(k * D)` floats for shared codebooks.

## Edge Cases
- **Non-divisible dimension (`D % m != 0`):** Must raise `ValueError` rather than silently truncating trailing features.
- **Empty clusters during k-means:** If a centroid receives zero points in an iteration, dividing by zero produces `NaN`. Preserve its previous position or re-seed it safely.
- **Duplicate points / fewer unique points than `k`:** Empty clusters naturally occur; handling them cleanly guarantees finite codebooks.
- **Squared vs unsquared distances:** Storing `sqrt` in the lookup table breaks additivity across subspaces. If true L2 is needed for display, take `sqrt` only after summing across all `m` subspaces.
- **Integer indexing dtype:** Use `np.intp` when indexing `lut` or counting with `np.bincount` to stay compatible with 32-bit Pyodide runtimes.

## Production Pitfalls
- **Ignoring subspace correlation:** Standard PQ assumes features are evenly spread across contiguous slices. When variance is concentrated in a few coordinates (e.g., PCA-rotated embeddings), Optimized PQ (OPQ) learns an orthogonal rotation `R` before splitting to dramatically boost Recall@K.
- **Using raw `codes` as `uint8` for arithmetic:** Computing `codes + offset` can overflow `uint8` at 255; cast to `np.intp` before index math.
- **Skipping re-ranking:** Pure PQ ranks candidates approximately. Production RAG engines routinely fetch the top `10 * K` PQ candidates and re-score them against exact full-precision vectors (or int8/disk vectors) to recover near-100% Recall@K.

## Alternative Formulation
The alternative solution computes pairwise squared distances using the expanded quadratic identity `||a||^2 + ||b||^2 - 2 a @ b.T` (clamped at `0.0` against tiny negative rounding noise) and accumulates ADC distances via an explicit subspace loop over `range(m)`.
