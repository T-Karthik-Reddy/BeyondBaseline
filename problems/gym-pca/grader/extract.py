import json
import numpy as np
import solution


def run_extract(seed: int = 402):
    rng = np.random.default_rng(seed)
    t = rng.normal(0.0, 1.0, size=(200, 2))
    proj = np.array([
        [3.0, 1.5, -0.5, 0.2, 2.0],
        [-0.4, 2.2, 1.8, -1.0, 0.3],
    ], dtype=np.float64)
    offset = np.array([10.0, -5.0, 3.0, 8.0, -2.0], dtype=np.float64)
    X = t @ proj + offset + rng.normal(0.0, 0.08, size=(200, 5))

    pca = solution.fit_pca(X, n_components=2)
    Z = solution.transform(X, pca["components"], pca["mean"])
    X_rec = solution.reconstruct(Z, pca["components"], pca["mean"])
    pca_full = solution.fit_pca(X, n_components=5)

    return {
        "mean": np.asarray(pca["mean"], dtype=np.float64).tolist(),
        "components": np.asarray(pca["components"], dtype=np.float64).tolist(),
        "evr": np.asarray(pca["explained_variance_ratio"], dtype=np.float64).tolist(),
        "evr_full_sum": float(np.sum(pca_full["explained_variance_ratio"])),
        "recon_mse": float(np.mean((X - X_rec) ** 2)),
        "Z_shape": list(np.asarray(Z).shape),
        "Z_cov_diag": np.var(Z, axis=0).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
