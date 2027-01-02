import math


def grade(payload: dict, seed: int = 909) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    t = float(payload.get("t", 2.0))
    logits = [-2.0, 0.0, 2.0, 4.0]
    expected_probs = [1.0 / (1.0 + math.exp(-(x / t))) for x in logits]
    probs = payload.get("probs") or []
    scale_ok = len(probs) == 4 and all(abs(a - b) < 1e-6 for a, b in zip(probs, expected_probs))
    add(
        "divide-by-temp",
        "Temperature scaling divides logits by T",
        scale_ok,
        f"probs={probs}, expected={[round(v, 5) for v in expected_probs]}",
    )

    rejected = payload.get("rejected") or {}
    reject_ok = all(rejected.get(k) is True for k in ("0.0", "-2.0", "nan"))
    add(
        "reject-invalid-temp",
        "Non-positive and non-finite temperatures raise ValueError",
        reject_ok,
        f"rejected={rejected}",
    )

    top_ece = float(payload.get("top_bin_ece", -1.0))
    mixed_ece = float(payload.get("mixed_ece", -1.0))
    ece_ok = abs(top_ece - 1.0) < 1e-6 and abs(mixed_ece - 0.5) < 1e-6
    add(
        "top-bin-included",
        "ECE includes predictions with p == 1.0 in the final bin",
        ece_ok,
        f"top_bin_ece={top_ece}, mixed_ece={mixed_ece}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"top_bin_ece": top_ece},
    }
