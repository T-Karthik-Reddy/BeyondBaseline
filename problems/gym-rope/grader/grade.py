import numpy as np


def _rope(x, positions, base=10000.0):
    out = np.zeros_like(x)
    d = x.shape[-1]
    for t, p in enumerate(positions):
        for i in range(d // 2):
            angle = p * base ** (-2 * i / d)
            a, b = x[..., t, 2 * i], x[..., t, 2 * i + 1]
            out[..., t, 2 * i] = a * np.cos(angle) - b * np.sin(angle)
            out[..., t, 2 * i + 1] = a * np.sin(angle) + b * np.cos(angle)
    return out


def _array(got):
    try:
        return np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros(0)


def _close(got, want):
    g = _array(got)
    return g.shape == np.shape(want) and bool(np.allclose(g, want, rtol=0, atol=1e-8))


def grade(payload: dict, seed: int = 844) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, 3, 12, 8))
    q, k = rng.normal(size=(1, 16)), rng.normal(size=(1, 16))
    full = _rope(x, range(12))
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    got = _array(payload.get("full"))
    add("values", "Rotated values for a batch with heads", _close(got, full), f"shape {list(got.shape)}")
    moved = got.shape == full.shape and not np.allclose(got[..., 1:, :], x[..., 1:, :])
    add("length", "Vectors turn but keep their length",
        moved and np.allclose(np.linalg.norm(got, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-8),
        "compared with the length of each input vector")
    add("zero", "Position 0 changes nothing, and x is not modified",
        _close(payload.get("zero"), x[0]) and payload.get("unchanged") is True, f"x left unchanged: {payload.get('unchanged')}")
    want = float(np.sum(_rope(q, [3]) * _rope(k, [1])))
    other = float(np.sum(_rope(q, [3]) * _rope(k, [2])))
    add("relative", "The score depends only on the distance",
        _close(payload.get("same_distance"), [want] * 3) and _close(payload.get("other_distance"), other),
        f"distance 2 at three places: {payload.get('same_distance')}")
    add("cache", "One token at position 7 matches row 7", _close(payload.get("one_token"), full[:, :, 7:8]), "as used with a KV-cache")
    add("positions", "Any positions and any base", _close(payload.get("scattered"), _rope(x[0, 0, :3], [5, 900, 2], 500.0)),
        "positions 5, 900 and 2 with base 500")
    add("odd", "An odd number of features raises ValueError", payload.get("odd") is True, f"raised: {payload.get('odd')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
