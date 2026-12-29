import numpy as np


def grade(payload: dict, seed: int = 402) -> dict:
    rng = np.random.default_rng(seed)
    t = rng.normal(0.0, 1.0, size=(200, 2))
    proj = np.array([
        [3.0, 1.5, -0.5, 0.2, 2.0],
        [-0.4, 2.2, 1.8, -1.0, 0.3],
    ], dtype=np.float64)
    offset = np.array([10.0, -5.0, 3.0, 8.0, -2.0], dtype=np.float64)
    X = t @ proj + offset + rng.normal(0.0, 0.08, size=(200, 5))

    true_mean = X.mean(axis=0)
    _, s, _ = np.linalg.svd(X - true_mean, full_matrices=False)
    true_evr = (s[:2] ** 2) / np.sum(s ** 2)

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    mean = np.asarray(payload["mean"], dtype=np.float64)
    add("mean", "Centered feature mean matches data", mean.shape == (5,) and np.allclose(mean, true_mean, atol=1e-7), f"max err {float(np.max(np.abs(mean - true_mean))):.2e}" if mean.shape == (5,) else "shape mismatch")

    comp = np.asarray(payload["components"], dtype=np.float64)
    ortho_ok = comp.shape == (2, 5) and np.allclose(comp @ comp.T, np.eye(2), atol=1e-7)
    add("orthonormal", "Components are orthonormal (V @ V.T = I)", ortho_ok, "exact identity" if ortho_ok else "not orthonormal")

    evr = np.asarray(payload["evr"], dtype=np.float64)
    evr_ok = evr.shape == (2,) and np.allclose(evr, true_evr, atol=1e-6) and abs(float(payload["evr_full_sum"]) - 1.0) < 1e-6
    add("evr", "Explained variance ratios accurate & sum to 1", evr_ok, f"evr={np.round(evr, 4).tolist()}")

    rec_mse = float(payload["recon_mse"])
    rec_ok = payload["Z_shape"] == [200, 2] and np.isfinite(rec_mse) and rec_mse < 0.01
    add("recon", "Rank-2 reconstruction MSE < 0.01", rec_ok, f"MSE={rec_mse:.5f}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"recon_mse": rec_mse, "checks_passed": passed_count},
    }
