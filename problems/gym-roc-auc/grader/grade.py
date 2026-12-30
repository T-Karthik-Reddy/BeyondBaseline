import numpy as np


def _expected(y, s):
    auc_wins = 0.0
    ap = 0.0
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    tp = seen = neg_above = 0
    for value in np.unique(s)[::-1]:
        here = s == value
        p, n = int(np.sum(here & (y == 1))), int(np.sum(here & (y == 0)))
        auc_wins += p * (n_neg - neg_above - n + 0.5 * n)
        neg_above += n
        tp += p
        seen += p + n
        ap += p / n_pos * tp / seen
    return [auc_wins / (n_pos * n_neg), ap]


def _close(got, want):
    try:
        g = np.asarray(got, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return g.shape == np.shape(want) and bool(np.allclose(g, want, rtol=0, atol=1e-9))


def grade(payload: dict, seed: int = 811) -> dict:
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.3).astype(int)
    distinct = rng.normal(size=300) + y
    tied = np.round(distinct, 0)
    big_y = (rng.random(40000) < 0.5).astype(int)
    big_s = np.round(rng.normal(size=40000) + 0.5 * big_y, 2)
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def value(case, want, cid, name):
        got = payload.get(case)
        add(cid, name, _close(got, want), f"[AUC, AP] = {got}")

    value("distinct", _expected(y, distinct), "distinct", "Scores without ties")
    want = _expected(y, tied)
    value("tied", want, "tied", "Tied scores count as half a win")
    first, last = payload.get("positives_first"), payload.get("positives_last")
    add("order", "Row order does not change the result", _close(first, want) and _close(last, want),
        f"positives first: {first}, positives last: {last}")
    value("all_equal", [0.5, float(np.mean(y))], "all-equal", "A constant score gives AUC 0.5 and AP equal to the share of positives")
    add("extremes", "Perfect and reversed rankings",
        _close(payload.get("perfect"), [1.0, 1.0]) and _close(payload.get("reversed"), _expected(y, -distinct)),
        f"perfect: {payload.get('perfect')}, reversed: {payload.get('reversed')}")
    value("large", _expected(big_y, big_s), "large", "40,000 rows")
    add("errors", "Missing classes raise ValueError", payload.get("raises") == [True] * 3, f"raised: {payload.get('raises')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
