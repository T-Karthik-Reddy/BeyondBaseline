import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.7, 0.9, size=400)
    # Overconfident at both ends, so the gaps have different signs and the number of bins matters.
    y = (rng.random(400) < 0.3 + 0.4 * p).astype(np.float64)
    return y, p


def _ece(y, p, n_bins):
    gaps = [0.0] * n_bins
    for yi, pi in zip(y, p):
        gaps[min(int(pi * n_bins), n_bins - 1)] += pi - yi
    return sum(abs(g) for g in gaps) / len(y)


def grade(payload: dict, seed: int = 508) -> dict:
    y, p = _data(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def close(case, key, want):
        got = (payload.get(case) or {}).get(key)
        return got is not None and abs(got - want) < 1e-6, f"{key}={got}, expected {want:.5f}"

    add("brier", "Brier score on 400 predictions", *close("bins_5", "brier", float(np.mean((p - y) ** 2))))
    add("ece", "ECE with 5 bins", *close("bins_5", "ece", _ece(y, p, 5)))
    add("ece-15", "ECE with 15 bins", *close("bins_15", "ece", _ece(y, p, 15)))
    add("ece-1", "ECE with a single bin", *close("bins_1", "ece", _ece(y, p, 1)))
    add("edges", "Probabilities of exactly 0 and 1 are counted", *close("edges", "ece", 0.5))
    add("perfect", "Perfect predictions score 0", close("perfect", "ece", 0.0)[0] and close("perfect", "brier", 0.0)[0], str(payload.get("perfect")))

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
