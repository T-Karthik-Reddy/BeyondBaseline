import math

import numpy as np


def _data(seed):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(8), size=5), rng.dirichlet(np.ones(8) * 0.7, size=5)


def _expected(p, q, eps=1e-12):
    entropy = -sum(a * math.log(a) for a in p if a > 0)
    cross = -sum(a * math.log(max(b, eps)) for a, b in zip(p, q) if a > 0)
    return [entropy, cross, cross - entropy]


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 505) -> dict:
    P, Q = _data(seed)
    want = np.array([_expected(p, q) for p, q in zip(P, Q)])
    got = np.array(payload.get("random"), dtype=np.float64)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    for i, (cid, name) in enumerate((("entropy", "Entropy of P"), ("cross", "Cross-entropy of P and Q"), ("kl", "KL(P || Q), not KL(Q || P)"))):
        add(cid, name, _close(got[:, i], want[:, i]), f"5 random pairs, first is {got[0, i]:.5f}")
    add("same", "KL(P || P) is 0", _close((payload.get("same") or [None] * 3)[2], 0.0), f"got {payload.get('same')}")
    add("zero-p", "Zeros in P add nothing",
        _close(payload.get("zero_p"), _expected([0.5, 0.5, 0.0], [0.8, 0.15, 0.05])) and _close(payload.get("zero_both"), _expected([0.3, 0.7, 0.0], [0.6, 0.4, 0.0])),
        f"got {payload.get('zero_p')}")
    add("zero-q", "Zeros in Q count as eps",
        _close(payload.get("zero_q"), _expected([0.5, 0.3, 0.2], [0.5, 0.5, 0.0])) and _close(payload.get("zero_q_eps"), _expected([0.5, 0.3, 0.2], [0.5, 0.5, 0.0], 1e-9)),
        f"got {payload.get('zero_q')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
