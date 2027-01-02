# Editorial: Low-Latency Retrieval

## Core Intuition
Exact cosine search over 4,000 unit-normalized 64D `float64` vectors gets `Recall@10 = 1.00`, but stores ~2,000 KB of raw floats. Hitting the Gold targets (`Recall@10 >= 0.94`, size `<= 80 KB`, search `<= 2x` reference) exploits **numeric precision** and **intrinsic dimensionality**.

Storing `int8` instead of `float64` cuts bytes 8x (~266 KB, recall ~0.97), passing the 300 KB cap but missing Gold. When embeddings live in a lower-dimensional subspace, projecting onto the top `r` SVD vectors discards noise while preserving inner products: `q · x ≈ (q V_rᵀ) · (x V_rᵀ)`.

## Exact Solution Walkthrough
In `solutions/reference.py`:
1. Compute thin SVD `_, _, vt = np.linalg.svd(docs, full_matrices=False)` and keep the top `r = 15` vectors as `axes` (`float32`, shape `(15, 64)`).
2. Project documents: `projected = docs @ axes.T` (shape `(4000, 15)`).
3. Quantize each dimension symmetrically to `int8`: `scale = max(|projected|, axis=0) / 127.0` (`float32`) and `codes = round(projected / scale).astype(int8)`.
4. At query time, project queries onto `axes`, multiply by `scale` instead of dequantizing `codes`, and score in one matmul: `scores = q @ codes.T`.
5. Pick top-`k` with `np.argpartition(-scores, k, axis=1)[:, :k]` and sort only those `k` items via `np.argsort`.

The alternative (`solutions/alternative.py`) skips SVD and applies one global `int8` scale across all 64 dims — simpler, 266 KB, recall ~0.97, but over the 80 KB Gold cap.

## Tradeoffs & Complexity
Recall bends sharply at 14 dimensions (`int8`):
- **8 dims:** `0.43`, ~33 KB
- **12 dims:** `0.79`, ~50 KB
- **14 dims:** `0.97`, ~58 KB
- **24 dims:** `0.97`, ~100 KB
- **64 dims:** `0.97`, ~266 KB

For `N` docs, `D` dims, `r` kept dims, and `Q` queries, storage drops from `O(N × D)` `float64` to `O(N × r)` `int8` plus `O(r × D)` `float32`. Scoring drops from `O(Q × N × D)` to `O(Q × r × D + Q × N × r)`, and `argpartition` replaces `O(N log N)` sorting with `O(N + k log k)`.

## Edge Cases & Failure Modes
- **Zero-variance axes:** If a projected column is all zeros, `scale` is `0.0` and divides by zero; guard with `np.maximum(scale, 1e-12)`.
- **Query-side scaling:** Scaling `q` by `scale` is mathematically identical to dequantizing `codes` (bilinearity) while saving `N × r` multiplications per query.
- **Subspace drift:** SVD axes fit on `docs` alone lose recall if future queries carry energy orthogonal to the corpus.

## Production Lessons
Real embedding spaces rarely have a cliff as sharp as 14 dims, so plot Recall@k vs. bytes and latency on held-out traffic before choosing `r`. Pair SVD/PCA with per-dimension quantization and batched BLAS matmuls before adopting heavier ANN indexes like HNSW or IVF-PQ.
