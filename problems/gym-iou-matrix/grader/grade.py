import numpy as np


def grade(payload: dict, seed: int = 601) -> dict:
    got = np.asarray(payload["iou"], dtype=np.float64)
    ref = np.array([[1.0 / 7.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    ok = got.shape == ref.shape and np.allclose(got, ref, atol=1e-6)
    return {"passed": bool(ok), "score": 100 if ok else 0, "summary": "1/1 checks passed" if ok else "IoU mismatch", "checks": [{"id": "iou", "name": "Pairwise IoU matrix matches exact values", "passed": bool(ok), "message": f"max_err={float(np.max(np.abs(got - ref))):.2e}" if got.shape == ref.shape else "shape mismatch"}], "metrics": {"checks_passed": int(ok)}}
