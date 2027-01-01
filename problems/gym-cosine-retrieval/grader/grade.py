import numpy as np


def grade(payload: dict, seed: int = 504) -> dict:
    idx = np.asarray(payload["idx"], dtype=np.int64)
    top1_ok = idx.shape == (3, 3) and idx[0, 0] == 2 and idx[1, 0] == 11 and idx[2, 0] == 0
    zero_ok = idx.shape == (3, 3) and 5 not in idx[:, 0].tolist()
    checks = [
        {"id": "top1", "name": "Top-1 retrieves exact scaled match", "passed": bool(top1_ok), "message": f"top1={idx[:, 0].tolist() if idx.ndim == 2 else 'bad shape'}"},
        {"id": "zero", "name": "Zero-norm doc does not cause NaN/rank-1 hijack", "passed": bool(zero_ok), "message": "safe zero-norm handling" if zero_ok else "zero-norm bug"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
