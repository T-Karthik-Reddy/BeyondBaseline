import json
import pickle
import time

import numpy as np

import retrieval


def _vectors(seed):
    rng = np.random.default_rng(seed)
    n_docs, n_queries, dim, latent = 4000, 120, 64, 14
    basis = rng.normal(size=(latent, dim))
    centers = rng.normal(size=(40, latent)) * 1.6
    n = n_docs + n_queries
    z = centers[rng.integers(0, 40, n)] + rng.normal(size=(n, latent))
    x = z @ basis + 0.55 * rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x[:n_docs], x[n_docs:]


def run_extract(seed: int = 77):
    docs, queries = _vectors(seed)
    blob = pickle.dumps(retrieval.build_index(docs.copy()), protocol=4)
    index = pickle.loads(blob)
    best, found = float("inf"), None
    for _ in range(3):
        start = time.perf_counter()
        found = retrieval.search(index, queries.copy(), 10)
        best = min(best, (time.perf_counter() - start) * 1000.0)
        if best > 1000.0:
            break
    return {
        "found": np.asarray(found).astype(int).tolist(),
        "index_bytes": len(blob),
        "elapsed_ms": float(best),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
