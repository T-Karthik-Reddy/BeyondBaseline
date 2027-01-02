# Editorial: Cosine Top-K Retrieval & Recall@K

## Intuition & Math

Cosine similarity measures the angle between two vectors independent of magnitude:

`cos(q, d) = (q · d) / (‖q‖₂ × ‖d‖₂)`.

For dense retrieval, angle invariance handles varying document lengths or encoder scales. Once every query and document row is L2-normalized (`q̂ = q / ‖q‖₂`, `d̂ = d / ‖d‖₂`), cosine similarity reduces to a pure matrix product: `S = Q̂ D̂ᵀ`, where `S[i, j]` scores query `i` against document `j`.

## Algorithm Walkthrough

The reference normalizes both matrices row-wise with a `1e-12` floor:

```python
qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
dn = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
sim = qn @ dn.T
return np.argsort(-sim, axis=1)[:, :k].astype(np.int64)
```

`keepdims=True` keeps shapes `(N_q, 1)` and `(N_d, 1)` so broadcasting divides each row by its own norm. Clamping with `np.maximum(..., 1e-12)` prevents `0 / 0 = NaN` on zero vectors while keeping their numerator `0`, yielding similarity `0.0` against every vector.

One BLAS call `qn @ dn.T` produces the `(N_q, N_d)` similarity matrix. Negating `sim` flips ascending `np.argsort` into descending order, and `[:, :k]` returns the top-`k` indices as `int64`.

## Complexity

For `N_q` queries, `N_d` documents, and dimension `D`:
- **Time**: `O((N_q + N_d) × D)` normalization, `O(N_q × N_d × D)` matmul, and `O(N_q × N_d log N_d)` full sort. Using `np.argpartition` plus sorting only the top `k` improves selection to `O(N_q × (N_d + k log k))`.
- **Space**: `O(N_q × N_d + (N_q + N_d) × D)`.

## Edge Cases & Pitfalls

- **Zero vectors**: Raw division creates `NaN`s that corrupt `argsort`. Note that if all other similarities are negative, a zero vector (`0.0`) legitimately outranks them.
- **`maximum` vs. addition**: `norm + eps` shrinks unit vectors slightly; `np.maximum(norm, eps)` leaves non-zero vectors unchanged.
- **Memory blowup**: Materializing `sim` for `N_q = 10,000` and `N_d = 1,000,000` takes `80 GB` in `float64`.

## Production Lessons

Pre-normalize document vectors once at index time in `float32` (or quantized codes). Exact batched `Q̂ D̂ᵀ` is fast up to ~`100K` vectors; beyond that, adopt ANN indices (HNSW or IVF-PQ) and track Recall@K against an exact sample.
