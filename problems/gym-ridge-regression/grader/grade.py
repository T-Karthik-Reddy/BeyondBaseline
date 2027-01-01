import numpy as np


def grade(payload: dict, seed: int = 501) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.normal(5.0, 2.0, size=(120, 4))
    X[:, 3] = 0.98 * X[:, 0] + rng.normal(0.0, 0.05, size=120)
    true_w = np.array([2.0, -1.5, 0.7, 0.5])
    y = X @ true_w + 12.0 + rng.normal(0.0, 0.3, size=120)
    xm, ym = X.mean(0), float(y.mean())
    Xc, yc = X - xm, y - ym
    ref_w = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(4), Xc.T @ yc)
    ref_b = float(ym - xm @ ref_w)
    ref_w0 = np.linalg.solve(Xc.T @ Xc + 1000.0 * np.eye(4), Xc.T @ yc)
    ref_b0 = float(ym - xm @ ref_w0)

    w = np.asarray(payload["w"], dtype=np.float64)
    b = float(payload["b"])
    checks = [
        {"id": "w", "name": "Slope vector matches closed-form Ridge", "passed": bool(w.shape == (4,) and np.allclose(w, ref_w, atol=1e-6)), "message": f"max_err={float(np.max(np.abs(w - ref_w))):.2e}" if w.shape == (4,) else "shape mismatch"},
        {"id": "b", "name": "Unpenalized intercept matches", "passed": bool(abs(b - ref_b) < 1e-5), "message": f"b={b:.4f}, ref={ref_b:.4f}"},
        {"id": "shrink", "name": "Heavy L2 shrinks slopes while keeping intercept unpenalized", "passed": bool(float(payload["w_heavy_norm"]) < float(np.linalg.norm(w)) and abs(float(payload["b_heavy"]) - ref_b0) < 1e-4), "message": f"||w_1000||={float(payload['w_heavy_norm']):.3f}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
