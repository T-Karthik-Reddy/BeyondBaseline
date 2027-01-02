import math

import numpy as np


def _grads(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0, s, size=shape) for s, shape in ((3.0, (4, 5)), (0.1, (7,)), (1.0, (2, 3, 2)))]


def _close(got, want, tol=1e-6):
    try:
        g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def _all_close(got, want):
    return isinstance(got, list) and len(got) == len(want) and all(_close(g, w, 1e-5) for g, w in zip(got, want))


def grade(payload: dict, seed: int = 604) -> dict:
    grads = _grads(seed)
    total = math.sqrt(sum(float(x) ** 2 for g in grads for x in g.ravel()))
    over, under, zero = (payload.get(k) or {} for k in ("over", "under", "zero"))
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("norm", "Total norm is taken over every array", _close(over.get("total"), total) and _close(under.get("total"), total), f"got {over.get('total')}, expected {total:.5f}")
    add("clip", "Every array is scaled by the same factor", _all_close(over.get("clipped"), [g * 2.0 / total for g in grads]), "max_norm=2.0, three arrays of different shapes")
    add("under", "Gradients under the limit are unchanged", _all_close(under.get("clipped"), grads), "max_norm=1000.0")
    add("zero", "All-zero gradients stay zero", _close(zero.get("total"), 0.0) and _all_close(zero.get("clipped"), [np.zeros(3), np.zeros((2, 2))]), f"total={zero.get('total')}")
    add("inputs", "The input arrays are not modified", over.get("inputs_kept") is True, "compared before and after the call")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
