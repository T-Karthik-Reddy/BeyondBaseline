import numpy as np


def grade(payload: dict, seed: int = 508) -> dict:
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 0], dtype=np.float64)
    p = np.array([0.1, 0.2, 0.9, 0.85, 0.55, 0.95, 0.7, 0.3, 1.0, 0.05], dtype=np.float64)
    ref_b = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, 6)
    ref_e = 0.0
    for i in range(5):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == 4 else p < edges[i + 1])
        if np.any(m):
            ref_e += (np.sum(m) / len(y)) * abs(float(p[m].mean() - y[m].mean()))
    b, e = float(payload["brier"]), float(payload["ece"])
    checks = [
        {"id": "brier", "name": "Brier score matches exact MSE", "passed": abs(b - ref_b) < 1e-6, "message": f"brier={b:.5f}, ref={ref_b:.5f}"},
        {"id": "ece", "name": "ECE matches uniform-bin calculation", "passed": abs(e - ref_e) < 1e-6, "message": f"ece={e:.5f}, ref={ref_e:.5f}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"brier": b, "ece": e}}
