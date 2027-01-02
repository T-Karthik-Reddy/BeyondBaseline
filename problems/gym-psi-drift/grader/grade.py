import math

import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    expected = rng.gamma(2.0, 1.5, size=1000)
    return expected, rng.gamma(2.0, 1.5, size=800), rng.gamma(2.0, 1.5, size=700) * 1.6 - 1.0


def _psi(expected, actual, n_bins=10, eps=1e-6):
    # Only the inner edges are needed: everything beyond them falls in the first or last bin.
    inner = np.quantile(expected, [i / n_bins for i in range(1, n_bins)])

    def shares(values):
        bins = np.searchsorted(inner, values, side="right")
        return [max(float(np.mean(bins == b)), eps) for b in range(n_bins)]

    return sum((a - e) * math.log(a / e) for e, a in zip(shares(expected), shares(actual)))


def grade(payload: dict, seed: int = 506) -> dict:
    expected, clean, drifted = _data(seed)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def close(case, want):
        got = payload.get(case)
        return got is not None and abs(got - want) < 1e-6, f"got {got}, expected {want:.5f}"

    add("same", "The same data gives 0", *close("same", 0.0))
    add("clean", "New sample from the same distribution", *close("clean", _psi(expected, clean)))
    add("drift", "Shifted and stretched sample", *close("drifted", _psi(expected, drifted)))
    add("bins", "n_bins=4", *close("bins_4", _psi(expected, drifted, n_bins=4)))
    add("outside", "Values above the expected range go in the last bin", *close("outside", _psi(expected, expected + 1000.0)))
    add("eps", "Values below the range, with eps=0.001", *close("outside_eps", _psi(expected, expected - 1000.0, eps=1e-3)))

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
