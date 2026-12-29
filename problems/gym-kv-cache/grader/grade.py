import numpy as np


def grade(payload: dict, seed: int = 502) -> dict:
    rng = np.random.default_rng(seed)
    T, D = 10, 8
    Q = rng.normal(0.0, 1.0, size=(T, D))
    K = rng.normal(0.0, 1.0, size=(T, D))
    V = rng.normal(0.0, 1.0, size=(T, D))
    scores = np.where(np.tril(np.ones((T, T), dtype=bool)), (Q @ K.T) / np.sqrt(D), -np.inf)
    s = scores - np.max(scores, axis=-1, keepdims=True)
    expected = (np.exp(s) / np.sum(np.exp(s), axis=-1, keepdims=True)) @ V

    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    fo = np.asarray(payload["full_out"], dtype=np.float64)
    co = np.asarray(payload["cached_out"], dtype=np.float64)

    full_ok = fo.shape == expected.shape and np.allclose(fo, expected, atol=1e-8)
    add("full", "Full causal attention matches reference", full_ok, f"max err {float(np.max(np.abs(fo - expected))):.2e}" if fo.shape == expected.shape else "shape mismatch")

    eq_ok = co.shape == expected.shape and np.allclose(co, expected, atol=1e-8) and np.allclose(co, fo, atol=1e-8)
    add("equivalence", "KV-cache output equals full recomputation", eq_ok, f"max diff {float(np.max(np.abs(co - fo))):.2e}" if co.shape == fo.shape else "shape mismatch")

    exp_shapes = [[t + 1, D] for t in range(T)]
    shape_ok = payload["cache_shapes"] == exp_shapes
    add("cache-growth", "Cache grows by 1 token per decoding step", shape_ok, f"final shape {payload['cache_shapes'][-1]}" if payload["cache_shapes"] else "empty")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
