import math

import numpy as np


def _expected(seed, steps=60, n=50, d=6, batch=8):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = X @ rng.normal(size=d) + rng.normal(scale=0.1, size=n)
    w, v = np.zeros(d), np.zeros(d)
    for step in range(steps):
        epoch, index = divmod(step, n // batch)
        rows = np.random.default_rng([seed, epoch]).permutation(n)[index * batch:(index + 1) * batch]
        lr = 0.05 * (step + 1) / 10 if step < 10 else 0.025 * (1 + math.cos(math.pi * (step - 10) / 50))
        v = 0.9 * v + 2 * X[rows].T @ (X[rows] @ w - y[rows]) / batch
        w = w - lr * v
    return w


def grade(payload: dict, seed: int = 909) -> dict:
    want = _expected(seed)
    checks = []

    def gap(got):
        try:
            g = np.asarray(got, dtype=np.float64)
        except (TypeError, ValueError):
            return float("inf")
        return float(np.max(np.abs(g - want))) if g.shape == want.shape and np.all(np.isfinite(g)) else float("inf")

    def add(cid, name, gaps):
        worst = max(gaps)
        checks.append({"id": cid, "name": name, "passed": worst < 1e-9, "message": f"largest weight difference {worst:.2e}"})
        return worst

    resumed = payload.get("resumed") or {}
    snapshot = payload.get("snapshot") or [None]
    add("full", "Uninterrupted training is unchanged", [gap(payload.get("full"))])
    add("split", "Several calls to train equal one long call", [gap(payload.get("split_calls"))])
    add("epoch-start", "Resume at the start of an epoch", [gap(resumed.get("12"))])
    worst = add("mid-epoch", "Resume during warmup and in the middle of an epoch", [gap(resumed.get(k)) for k in ("4", "27", "45")])
    add("many", "Five interruptions in one run", [gap(payload.get("many"))])
    add("snapshot", "A checkpoint does not change and can be restored twice",
        [gap(s) for s in snapshot] + [gap(payload.get("original_continues"))])

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"resume_gap": round(min(worst, 1e6), 6)},
    }
