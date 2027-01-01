import numpy as np


def grade(payload: dict, seed: int = 505) -> dict:
    m = payload["m"]
    same = payload["same"]
    ref_ent = float(np.log(2.0))
    ref_ce = float(-0.5 * np.log(0.8) - 0.5 * np.log(0.15))
    ref_kl = ref_ce - ref_ent
    checks = [
        {"id": "ent", "name": "Entropy handles zero entries accurately", "passed": abs(float(m["entropy"]) - ref_ent) < 1e-6, "message": f"H={float(m['entropy']):.5f}"},
        {"id": "ce", "name": "Cross-entropy matches reference", "passed": abs(float(m["cross_entropy"]) - ref_ce) < 1e-6, "message": f"CE={float(m['cross_entropy']):.5f}"},
        {"id": "kl", "name": "KL(P||Q) matches and KL(P||P) == 0", "passed": abs(float(m["kl"]) - ref_kl) < 1e-6 and abs(float(same["kl"])) < 1e-6, "message": f"KL={float(m['kl']):.5f}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"kl": float(m["kl"])}}
