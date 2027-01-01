import numpy as np


def grade(payload: dict, seed: int = 605) -> dict:
    got = np.asarray(payload["mat"], dtype=np.float64)
    vocab = list(payload["vocab"])
    ref_v = ["cat", "dog", "ran", "sat"]
    n = 3
    tf = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 2, 0]], dtype=np.float64)
    df = np.array([2, 2, 1, 1], dtype=np.float64)
    ref = tf * (np.log((1 + n) / (1 + df)) + 1.0)
    ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    checks = [
        {"id": "vocab", "name": "Sorted vocabulary matches", "passed": vocab == ref_v, "message": f"vocab={vocab}"},
        {"id": "mat", "name": "Smooth L2-normalized TF-IDF matrix matches", "passed": bool(got.shape == ref.shape and np.allclose(got, ref, atol=1e-6)), "message": f"max_err={float(np.max(np.abs(got - ref))):.2e}" if got.shape == ref.shape else "shape mismatch"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
