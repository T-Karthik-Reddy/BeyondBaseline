import numpy as np


def grade(payload: dict, seed: int = 101) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(120, 4))
    w_true = np.array([2.5, -1.3, 0.7, 3.2], dtype=np.float64)
    b_true = -0.8
    y = X @ w_true + b_true + rng.normal(0.0, 0.05, size=(120,))
    w0 = np.array([0.4, -0.2, 0.1, 0.8], dtype=np.float64)
    b0 = 0.3
    expected_loss0 = float(np.mean((X @ w0 + b0 - y) ** 2))
    err0 = X @ w0 + b0 - y
    expected_dw = (2.0 / X.shape[0]) * (X.T @ err0)
    expected_db = float((2.0 / X.shape[0]) * np.sum(err0))

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    loss0 = float(payload["loss0"])
    add("mse", "MSE loss formula", np.isfinite(loss0) and abs(loss0 - expected_loss0) < 1e-8, f"got {loss0:.6f}, expected {expected_loss0:.6f}")

    dw = np.asarray(payload["dw"], dtype=np.float64)
    db = float(payload["db"])
    dw_err = float(np.max(np.abs(dw - expected_dw))) if dw.shape == expected_dw.shape else float("inf")
    db_err = abs(db - expected_db)
    add("grad-exact", "Analytical gradients (dw, db)", dw_err < 1e-7 and db_err < 1e-7, f"max dw err {dw_err:.2e}, db err {db_err:.2e}")

    hist = np.asarray(payload["history"], dtype=np.float64)
    mono_ok = len(hist) == 600 and np.all(np.isfinite(hist)) and np.all(np.diff(hist) <= 1e-9)
    add("monotonic", "Monotonic loss decrease (600 steps)", mono_ok, f"len={len(hist)}, start={float(hist[0]):.3f}, end={float(hist[-1]):.5f}" if len(hist) > 0 else "empty history")

    wf = np.asarray(payload["wf"], dtype=np.float64)
    bf = float(payload["bf"])
    param_ok = wf.shape == w_true.shape and np.allclose(wf, w_true, atol=0.05) and abs(bf - b_true) < 0.05
    add("converged", "Recovered parameters within tolerance", param_ok, f"max |w - w*| = {float(np.max(np.abs(wf - w_true))):.4f}" if wf.shape == w_true.shape else "shape mismatch")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"final_loss": float(payload["final_loss"]), "checks_passed": passed_count},
    }
