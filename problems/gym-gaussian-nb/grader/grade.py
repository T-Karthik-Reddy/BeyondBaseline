import numpy as np


def grade(payload: dict, seed: int = 503) -> dict:
    sums = np.asarray(payload["prob_sums"], dtype=np.float64)
    acc = float(payload["acc"])
    checks = [
        {"id": "norm", "name": "Posteriors sum to 1 via log-sum-exp", "passed": bool(sums.shape == (40,) and np.allclose(sums, 1.0, atol=1e-6)), "message": f"max_err={float(np.max(np.abs(sums - 1.0))):.2e}" if sums.shape == (40,) else "shape mismatch"},
        {"id": "acc", "name": "Separable Gaussian accuracy >= 0.95", "passed": acc >= 0.95, "message": f"acc={acc:.3f}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"accuracy": acc}}
