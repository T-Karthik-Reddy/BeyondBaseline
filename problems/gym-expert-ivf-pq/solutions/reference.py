import numpy as np


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sum(diff * diff, axis=-1)


def fit_pq(
    vectors: np.ndarray,
    m: int = 4,
    k: int = 16,
    max_iter: int = 25,
    seed: int = 0,
) -> np.ndarray:
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.ndim != 2:
        raise ValueError("vectors must be 2D")
    N, D = vecs.shape
    if m < 1 or D % m != 0:
        raise ValueError("D must be divisible by m >= 1")
    if k < 1 or k > N:
        raise ValueError("k must satisfy 1 <= k <= N")
    d_sub = D // m

    codebooks = np.empty((m, k, d_sub), dtype=np.float64)
    for j in range(m):
        sub = vecs[:, j * d_sub : (j + 1) * d_sub]
        rng = np.random.default_rng(int(seed) + j)
        init_idx = rng.choice(N, size=k, replace=False)
        centroids = sub[init_idx].copy()
        prev_labels = None
        for _ in range(int(max_iter)):
            dists = _pairwise_sq_dists(sub, centroids)
            labels = np.argmin(dists, axis=1).astype(np.intp)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels
            new_centroids = centroids.copy()
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    new_centroids[c] = np.mean(sub[mask], axis=0)
            centroids = new_centroids
        codebooks[j] = centroids
    return codebooks


def pq_encode(vectors: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    vecs = np.asarray(vectors, dtype=np.float64)
    cb = np.asarray(codebooks, dtype=np.float64)
    if vecs.ndim != 2 or cb.ndim != 3:
        raise ValueError("vectors must be 2D and codebooks must be 3D")
    N, D = vecs.shape
    m, k, d_sub = cb.shape
    if m * d_sub != D:
        raise ValueError("m * d_sub must equal D")

    dtype = np.uint8 if k <= 256 else np.intp
    codes = np.empty((N, m), dtype=dtype)
    for j in range(m):
        sub = vecs[:, j * d_sub : (j + 1) * d_sub]
        dists = _pairwise_sq_dists(sub, cb[j])
        codes[:, j] = np.argmin(dists, axis=1).astype(dtype)
    return codes


def pq_asymmetric_distances(
    query: np.ndarray,
    codes: np.ndarray,
    codebooks: np.ndarray,
) -> np.ndarray:
    q = np.asarray(query, dtype=np.float64)
    cd = np.asarray(codes, dtype=np.intp)
    cb = np.asarray(codebooks, dtype=np.float64)
    if q.ndim != 1 or cd.ndim != 2 or cb.ndim != 3:
        raise ValueError("Invalid shapes for query, codes, or codebooks")
    m, k, d_sub = cb.shape
    if q.shape[0] != m * d_sub or cd.shape[1] != m:
        raise ValueError("Dimension mismatch in ADC lookup")

    q_sub = q.reshape(m, d_sub)  # (m, d_sub)
    diff = q_sub[:, None, :] - cb  # (m, k, d_sub)
    lut = np.sum(diff * diff, axis=-1)  # (m, k)

    sub_idx = np.arange(m, dtype=np.intp)[None, :]
    return np.sum(lut[sub_idx, cd], axis=1).astype(np.float64)


def recall_at_k(true_neighbors, approx_neighbors, k: int) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    true_arr = np.asarray(true_neighbors, dtype=np.intp)
    approx_arr = np.asarray(approx_neighbors, dtype=np.intp)
    if true_arr.ndim != 2 or approx_arr.ndim != 2:
        raise ValueError("Neighbor lists must be 2D")
    if true_arr.shape[0] != approx_arr.shape[0] or true_arr.shape[0] == 0:
        raise ValueError("Query counts must match and be non-empty")
    if true_arr.shape[1] < k or approx_arr.shape[1] < k:
        raise ValueError("Neighbor arrays must contain at least k columns")

    total = 0.0
    Q = true_arr.shape[0]
    for i in range(Q):
        t_set = set(int(x) for x in true_arr[i, :k])
        a_set = set(int(x) for x in approx_arr[i, :k])
        total += len(t_set & a_set) / float(k)
    return float(total / Q)
