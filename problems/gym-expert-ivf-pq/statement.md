# Product Quantization (PQ) & Asymmetric Distance Lookup

At billion-vector scale, storing full `float32` embeddings in RAM is prohibitive. Product Quantization (PQ) splits each `D`-dimensional vector into `m` contiguous subspaces of dimension `d_sub = D // m`, learns a `k`-centroid codebook per subspace with k-means, and compresses each vector into `m` integer codes. At query time, Asymmetric Distance Computation (ADC) avoids decoding the database vectors by precomputing an `(m, k)` lookup table of squared L2 distances from the **unquantized** query to every centroid.

Implement four functions in **NumPy** only.

## 1. `fit_pq(vectors, m=4, k=16, max_iter=25, seed=0)`
- `vectors`: shape `(N, D)` float array.
- Raise `ValueError` if `vectors.ndim != 2`, `D % m != 0`, `m < 1`, or `not (1 <= k <= N)`.
- For each subspace `j = 0 .. m - 1`:
  - Extract slice `sub = vectors[:, j*d_sub : (j+1)*d_sub]`.
  - Run deterministic Lloyd's k-means for up to `max_iter` iterations (stopping early if cluster assignments stop changing).
  - Keep any empty cluster at its previous centroid.
- Return `codebooks` of shape `(m, k, d_sub)` as `float64`.

## 2. `pq_encode(vectors, codebooks)`
- `vectors`: shape `(N, D)`.
- `codebooks`: shape `(m, k, d_sub)` with `m * d_sub == D`; raise `ValueError` on shape mismatch.
- For each vector and subspace `j`, assign the index `c in [0, k)` minimizing squared Euclidean distance `||v_j - codebooks[j, c]||_2^2`.
- Return integer `codes` of shape `(N, m)` (use `np.uint8` when `k <= 256`, else `np.intp`).

## 3. `pq_asymmetric_distances(query, codes, codebooks)`
- `query`: 1D array of shape `(D,)`.
- `codes`: integer array of shape `(N, m)`.
- `codebooks`: array of shape `(m, k, d_sub)`.
- Build the `(m, k)` lookup table `lut[j, c] = ||query_j - codebooks[j, c]||_2^2`.
- Return `dists` of shape `(N,)` (`float64`) where `dists[i] = sum_{j=0}^{m-1} lut[j, codes[i, j]]`.

## 4. `recall_at_k(true_neighbors, approx_neighbors, k)`
- Given exact neighbor indices `true_neighbors` and approximate neighbor indices `approx_neighbors` (each shape `(Q, >= k)`), compute the mean fraction of the top-`k` true neighbors recovered in the top-`k` approximate neighbors.
- Return a plain Python `float` in `[0.0, 1.0]`. Raise `ValueError` if `k < 1` or query counts differ.

## What is tested
- Subspace codebooks have valid shape, finite centroids, and reduce quantization reconstruction MSE dramatically.
- `pq_encode` assigns every vector to its exact nearest centroid in every subspace.
- `pq_asymmetric_distances` matches exact squared L2 distance between the raw query and the reconstructed database vectors (`atol=1e-9`).
- On clustered high-dimensional embeddings, PQ + ADC achieves high Recall@10 compared to exact brute-force search.
- `recall_at_k` returns exact scores for perfect, partial, and disjoint rankings.
- Invalid dimensions (`D % m != 0`, `k > N`) raise `ValueError`.
