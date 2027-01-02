import numpy as np


def _sq_dists_gram(a, b):
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1)[None, :]
    return np.maximum(0.0, aa + bb - 2.0 * (a @ b.T))


def fit_pq(vectors, m=4, k=16, max_iter=25, seed=0):
    vecs = np.asarray(vectors, dtype=np.float64)
    if vecs.ndim != 2:
        raise ValueError("vectors must be 2D")
    N, D = vecs.shape
    if m < 1 or D % m != 0 or not (1 <= k <= N):
        raise ValueError("invalid PQ arguments")
    d_sub = D // m
    cb = np.zeros((m, k, d_sub), dtype=np.float64)
    for j in range(m):
        sub = vecs[:, j * d_sub : (j + 1) * d_sub]
        rng = np.random.default_rng(int(seed) + j)
        centers = sub[rng.choice(N, size=k, replace=False)].copy()
        prev = None
        for _ in range(max_iter):
            labels = np.argmin(_sq_dists_gram(sub, centers), axis=1).astype(np.intp)
            if prev is not None and np.array_equal(labels, prev):
                break
            prev = labels
            counts = np.bincount(labels, minlength=k)
            for c in range(k):
                if counts[c] > 0:
                    centers[c] = sub[labels == c].mean(axis=0)
        cb[j] = centers
    return cb


def pq_encode(vectors, codebooks):
    vecs = np.asarray(vectors, dtype=np.float64)
    cb = np.asarray(codebooks, dtype=np.float64)
    N, D = vecs.shape
    m, k, d_sub = cb.shape
    if m * d_sub != D:
        raise ValueError("D mismatch")
    dtype = np.uint8 if k <= 256 else np.intp
    codes = np.zeros((N, m), dtype=dtype)
    for j in range(m):
        sub = vecs[:, j * d_sub : (j + 1) * d_sub]
        codes[:, j] = np.argmin(_sq_dists_gram(sub, cb[j]), axis=1).astype(dtype)
    return codes


def pq_asymmetric_distances(query, codes, codebooks):
    q = np.asarray(query, dtype=np.float64)
    cd = np.asarray(codes, dtype=np.intp)
    cb = np.asarray(codebooks, dtype=np.float64)
    m, k, d_sub = cb.shape
    dists = np.zeros(cd.shape[0], dtype=np.float64)
    for j in range(m):
        qj = q[j * d_sub : (j + 1) * d_sub]
        lut_j = np.sum((cb[j] - qj[None, :]) ** 2, axis=1)
        dists += lut_j[cd[:, j]]
    return dists


def recall_at_k(true_neighbors, approx_neighbors, k):
    if k < 1:
        raise ValueError("k must be >= 1")
    t = np.asarray(true_neighbors, dtype=np.intp)
    a = np.asarray(approx_neighbors, dtype=np.intp)
    if t.shape[0] != a.shape[0] or t.shape[1] < k or a.shape[1] < k:
        raise ValueError("shape mismatch")
    hits = [len(set(t[i, :k].tolist()) & set(a[i, :k].tolist())) / k for i in range(t.shape[0])]
    return float(np.mean(hits))
