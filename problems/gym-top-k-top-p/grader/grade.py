import numpy as np


def _ref(logits, temperature=1.0, top_k=None, top_p=None):
    x = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        o = np.zeros_like(x)
        o[int(np.argmax(x))] = 1.0
        return o
    z = x / temperature
    z -= np.max(z)
    p = np.exp(z) / np.sum(np.exp(z))
    if top_k is not None and 0 < top_k < len(p):
        m = np.zeros_like(p, dtype=bool)
        m[np.argsort(p)[::-1][:top_k]] = True
        p = np.where(m, p, 0.0)
        p /= p.sum()
    if top_p is not None and 0 < top_p < 1:
        order = np.argsort(p)[::-1]
        sp = p[order]
        keep = (np.cumsum(sp) - sp) < top_p
        keep[0] = True
        out = np.zeros_like(p)
        out[order[keep]] = sp[keep]
        p = out / out.sum()
    return p


def grade(payload: dict, seed: int = 504) -> dict:
    logits = np.array([3.0, 2.0, 1.0, 0.2, -1.0, -3.0], dtype=np.float64)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    cases = [
        ("greedy", "Temperature <= 0 returns greedy one-hot", logits, dict(temperature=0.0)),
        ("temp_high", "Temperature scaling softens distribution", logits, dict(temperature=2.0)),
        ("top_k", "Top-K=2 keeps top 2 & renormalizes", logits, dict(temperature=1.0, top_k=2)),
        ("top_p", "Top-P=0.8 nucleus truncation", logits, dict(temperature=1.0, top_p=0.8)),
        ("tiny_p", "Tiny top-p keeps at least top-1 token", np.array([10.0, 0.0, -5.0]), dict(temperature=1.0, top_p=0.1)),
        ("both", "Combined top-k + top-p", logits, dict(temperature=1.0, top_k=4, top_p=0.8)),
    ]
    for key, label, arr, kw in cases:
        got = np.asarray(payload[key], dtype=np.float64)
        exp = _ref(arr, **kw)
        ok = got.shape == exp.shape and np.all(np.isfinite(got)) and abs(float(got.sum()) - 1.0) < 1e-8 and np.allclose(got, exp, atol=1e-8)
        add(key, label, ok, "exact match" if ok else f"got {np.round(got, 4).tolist()}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
