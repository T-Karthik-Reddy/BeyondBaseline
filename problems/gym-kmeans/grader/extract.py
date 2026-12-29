import json
import numpy as np
import solution


def run_extract(seed: int = 401):
    rng = np.random.default_rng(seed)
    c0 = rng.normal([-4.0, -4.0], 0.5, size=(50, 2))
    c1 = rng.normal([4.0, -3.5], 0.5, size=(50, 2))
    c2 = rng.normal([0.0, 4.5], 0.5, size=(50, 2))
    X = np.vstack([c0, c1, c2])
    init = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]], dtype=np.float64)

    # Empty cluster edge case (cluster 2 has no assigned points)
    empty_old = np.array([[0.0, 0.0], [5.0, 5.0], [99.0, 99.0]], dtype=np.float64)
    empty_labels = np.array([0, 0, 1, 1], dtype=np.int64)
    empty_X = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 5.0], [6.0, 5.0]], dtype=np.float64)
    updated_empty = solution.update_centroids(empty_X, empty_labels, 3, empty_old)

    centroids, labels, hist = solution.kmeans(X, init, max_iters=50, tol=1e-6)
    return {
        "centroids": np.asarray(centroids, dtype=np.float64).tolist(),
        "labels": np.asarray(labels, dtype=np.int64).tolist(),
        "history": [float(v) for v in hist],
        "updated_empty": np.asarray(updated_empty, dtype=np.float64).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
