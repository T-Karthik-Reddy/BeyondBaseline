import json
import numpy as np
import solution


def run_extract(seed: int = 924):
    rng = np.random.default_rng(seed)

    # Create clustered embeddings so PQ achieves strong Recall@K (each cluster has 10 true neighbors)
    n_clusters, d, per_cluster = 24, 16, 10
    centers = rng.normal(scale=4.0, size=(n_clusters, d))
    db = np.vstack([c + rng.normal(scale=0.3, size=(per_cluster, d)) for c in centers])
    queries = np.vstack([centers[i % n_clusters] + rng.normal(scale=0.3, size=(1, d)) for i in range(24)])

    m, k_cb = 4, 16
    codebooks = np.asarray(solution.fit_pq(db, m=m, k=k_cb, max_iter=25, seed=7), dtype=np.float64)
    codes = np.asarray(solution.pq_encode(db, codebooks), dtype=np.intp)

    # Reconstruct database vectors from codebooks and check reconstruction MSE
    d_sub = d // m
    recon = np.empty_like(db)
    for j in range(m):
        recon[:, j * d_sub : (j + 1) * d_sub] = codebooks[j, codes[:, j]]
    mse = float(np.mean((db - recon) ** 2))

    # ADC distances for first query vs exact squared L2 to reconstructed vectors
    adc0 = np.asarray(solution.pq_asymmetric_distances(queries[0], codes, codebooks), dtype=np.float64)
    exact_recon0 = np.sum((recon - queries[0]) ** 2, axis=1)
    adc_max_err = float(np.max(np.abs(adc0 - exact_recon0)))

    # Nearest centroid optimality check
    encode_optimal = True
    for j in range(m):
        sub = db[:, j * d_sub : (j + 1) * d_sub]
        dmat = np.sum((sub[:, None, :] - codebooks[j][None, :, :]) ** 2, axis=-1)
        if not np.array_equal(codes[:, j], np.argmin(dmat, axis=1)):
            encode_optimal = False

    # Recall@10 vs exact brute-force L2
    true_nn = []
    approx_nn = []
    for q in queries:
        td = np.sum((db - q) ** 2, axis=1)
        ad = np.asarray(solution.pq_asymmetric_distances(q, codes, codebooks), dtype=np.float64)
        true_nn.append(np.argsort(td)[:10].tolist())
        approx_nn.append(np.argsort(ad)[:10].tolist())
    rec10 = float(solution.recall_at_k(true_nn, approx_nn, 10))

    # Direct recall_at_k unit tests
    rec_perfect = float(solution.recall_at_k([[0, 1, 2], [3, 4, 5]], [[2, 0, 1], [5, 3, 4]], 3))
    rec_partial = float(solution.recall_at_k([[0, 1, 2, 3], [0, 1, 2, 3]], [[0, 2, 8, 9], [7, 8, 9, 10]], 4))

    # Validation check
    bad_raised = True
    try:
        solution.fit_pq(db, m=3, k=8)  # 16 % 3 != 0
        bad_raised = False
    except ValueError:
        pass
    try:
        solution.fit_pq(db[:5], m=4, k=10)  # k > N
        bad_raised = False
    except ValueError:
        pass

    return {
        "cb_shape": list(codebooks.shape),
        "codes_shape": list(codes.shape),
        "cb_finite": bool(np.all(np.isfinite(codebooks))),
        "mse": mse,
        "adc_max_err": adc_max_err,
        "encode_optimal": bool(encode_optimal),
        "rec10": rec10,
        "rec_perfect": rec_perfect,
        "rec_partial": rec_partial,
        "bad_raised": bool(bad_raised),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
