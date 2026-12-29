import numpy as np


def grade(payload: dict, seed: int = 401) -> dict:
    rng = np.random.default_rng(seed)
    c0 = rng.normal([-4.0, -4.0], 0.5, size=(50, 2))
    c1 = rng.normal([4.0, -3.5], 0.5, size=(50, 2))
    c2 = rng.normal([0.0, 4.5], 0.5, size=(50, 2))
    X = np.vstack([c0, c1, c2])
    true_centers = np.vstack([c0.mean(0), c1.mean(0), c2.mean(0)])

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    # 1. Empty cluster guard
    ue = np.asarray(payload["updated_empty"], dtype=np.float64)
    exp_ue = np.array([[1.0, 1.0], [5.0, 5.0], [99.0, 99.0]])
    empty_ok = ue.shape == (3, 2) and np.all(np.isfinite(ue)) and np.allclose(ue, exp_ue, atol=1e-8)
    add("empty-cluster", "Empty cluster preserves previous centroid", empty_ok, "preserved [99, 99] without NaN" if empty_ok else f"got {ue.tolist()}")

    # 2. Monotonic inertia decrease
    hist = np.asarray(payload["history"], dtype=np.float64)
    mono_ok = len(hist) >= 2 and np.all(np.isfinite(hist)) and np.all(np.diff(hist) <= 1e-8)
    add("monotonic", "Inertia monotonically non-increasing", mono_ok, f"iters={len(hist)}, start={float(hist[0]):.1f}, end={float(hist[-1]):.2f}" if len(hist) else "empty history")

    # 3. Centroids match true cluster means
    cent = np.asarray(payload["centroids"], dtype=np.float64)
    if cent.shape == (3, 2) and np.all(np.isfinite(cent)):
        # Match permutation by nearest true center
        dists = [float(np.min(np.linalg.norm(cent - tc, axis=1))) for tc in true_centers]
        max_d = max(dists)
        cent_ok = max_d < 0.05
    else:
        max_d = float("inf")
        cent_ok = False
    add("centroids", "Recovered 3 true cluster centroids", cent_ok, f"max center err {max_d:.4f}")

    # 4. Returned labels match final centroids
    labels = np.asarray(payload["labels"], dtype=np.int64)
    if labels.shape == (150,) and cent.shape == (3, 2):
        expected_lbl = np.argmin(np.sum((X[:, None, :] - cent[None, :, :]) ** 2, axis=-1), axis=1)
        lbl_ok = bool(np.array_equal(labels, expected_lbl))
    else:
        lbl_ok = False
    add("labels-consistent", "Final labels match returned centroids", lbl_ok, "exact match" if lbl_ok else "label/centroid mismatch")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count, "iters": int(len(hist))},
    }
