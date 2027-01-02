import math
from itertools import combinations

import numpy as np

# Made-up models with known answers. Each part adds a fixed amount, some pairs cover for each other,
# and every seed shifts all scores together, so only paired differences give the right interval.
FAKES = {
    "mixed": {"parts": ["a", "b", "c", "d"], "base": 0.5, "worth": {"a": 0.1, "b": 0.03, "c": -0.04, "d": 0.002}, "shared": {"b+d": 0.06}, "wobble": 0.02, "seeds": [3, 4, 7, 11, 12, 20]},
    "two_pairs": {"parts": ["z", "y", "x", "w"], "base": 0.4, "worth": {"z": 0.0, "y": 0.0, "x": 0.0, "w": 0.0}, "shared": {"z+x": 0.15, "y+w": 0.12}, "wobble": 0.008, "seeds": [1, 2, 5, 8, 9]},
    "close_call": {"parts": ["p", "q", "r"], "base": 0.6, "worth": {"p": 0.05, "q": 0.008, "r": 0.011}, "shared": {"q+r": 0.05, "p+q": 0.024}, "wobble": 0.004, "seeds": [0, 1, 2, 3, 4, 5, 6, 7]},
    "one_for_two": {"parts": ["g", "h", "i"], "base": 0.5, "worth": {"g": -0.012, "h": 0.0, "i": 0.0}, "shared": {"g+h": 0.05, "g+i": 0.07}, "wobble": 0.002, "seeds": [1, 2, 3, 4, 5]},
    "nothing_helps": {"parts": ["m", "n"], "base": 0.7, "worth": {"m": -0.02, "n": 0.0}, "shared": {}, "wobble": 0.0, "seeds": [2, 3, 4]},
}


def fake_run(spec, parts, seed):
    kept = set(parts)
    score = spec["base"] + 0.09 * math.sin(7.3 * seed)
    score += sum(spec["worth"][p] for p in kept)
    score += sum(v * (1 + 0.5 * math.sin(5.1 * seed)) for pair, v in spec["shared"].items() if kept & set(pair.split("+")))
    for i, p in enumerate(spec["parts"]):
        if p in kept:
            score += spec["wobble"] * math.sin(12.9 * seed + 78.2 * (i + 1))
    return score


INTERVALS = [[0.1, 0.2, 0.15, 0.05], [-0.02, 0.01], [0.3, 0.3, 0.3], [float(i % 5) for i in range(12)]]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 7: 2.365, 11: 2.201}


def _interval(d):
    d = np.asarray(d, dtype=np.float64)
    half = T95[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return [d.mean(), d.mean() - half, d.mean() + half]


def _scores(spec, removed=()):
    kept = [p for p in spec["parts"] if p not in removed]
    return np.array([fake_run(spec, kept, s) for s in spec["seeds"]])


def _rows(spec):
    rows = []
    for p in spec["parts"]:
        cost, low, high = _interval(_scores(spec) - _scores(spec, [p]))
        # Exact ties are rounding noise, not evidence.
        verdict = "needed" if low > 1e-12 else "harmful" if high < -1e-12 else "unclear"
        rows.append({"part": p, "cost": cost, "low": low, "high": high, "verdict": verdict})
    return rows


def _backups(spec, min_extra=0.02):
    full = _scores(spec)
    extra = lambda a, b: _scores(spec, [a]) + _scores(spec, [b]) - full - _scores(spec, [a, b])
    return [[a, b] for a, b in combinations(spec["parts"], 2) if _interval(extra(a, b))[1] > min_extra]


def _smallest(spec, max_cost=0.01):
    options = []
    for size in range(len(spec["parts"]) + 1):
        for kept in combinations(spec["parts"], size):
            cost = float(np.mean(_scores(spec) - _scores(spec, [p for p in spec["parts"] if p not in kept])))
            if cost <= max_cost or size == len(spec["parts"]):
                options.append((size, cost, list(kept)))
    return min(options)[2]


def _close(got, want):
    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=1e-7, atol=1e-9))


def grade(payload: dict, seed: int = 0) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    numbers = lambda rows: [[r["cost"], r["low"], r["high"]] for r in rows]
    label = lambda rows: ", ".join(f"{r['part']}: {r['verdict']}" for r in rows)
    pairs = lambda found: ", ".join(" + ".join(p) for p in found) or "none"

    got = payload["intervals"]
    add("interval", "Mean and 95% interval", len(got) == len(INTERVALS) and all(_close(g, _interval(d)) for g, d in zip(got, INTERVALS)),
        "first example: [" + ", ".join(f"{v:.4f}" for v in got[0]) + "]")

    fakes, want = payload["fakes"], {name: _rows(spec) for name, spec in FAKES.items()}
    same_parts = all([r["part"] for r in fakes[n]["rows"]] == FAKES[n]["parts"] for n in FAKES)
    add("costs", "Cost and interval of removing each part", same_parts and all(_close(numbers(fakes[n]["rows"]), numbers(want[n])) for n in FAKES), f"{len(FAKES)} models with known answers")
    add("verdicts", "Verdict for each part", same_parts and all([r["verdict"] for r in fakes[n]["rows"]] == [r["verdict"] for r in want[n]] for n in FAKES), label(fakes["mixed"]["rows"]))
    add("backups", "Pairs that cover for each other", all(fakes[n]["backups"] == _backups(FAKES[n]) for n in FAKES), "; ".join(f"{n}: {pairs(fakes[n]['backups'])}" for n in FAKES))
    add("smallest", "Smallest version that is good enough", all(fakes[n]["smallest"] == _smallest(FAKES[n]) for n in FAKES), "; ".join(f"{n}: {' + '.join(fakes[n]['smallest']) or 'no parts'}" for n in FAKES))
    add("settings", "min_extra and max_cost are used",
        payload["strict_backups"] == _backups(FAKES["two_pairs"], 0.13) and payload["loose_smallest"] == _smallest(FAKES["two_pairs"], 0.2),
        f"min_extra=0.13: {pairs(payload['strict_backups'])}; max_cost=0.2: {' + '.join(payload['loose_smallest']) or 'no parts'}")

    real = payload["real"]
    rows = {r["part"]: r for r in real["rows"]}
    verdicts = {"hidden": "needed", "scale": "needed", "ridge": "harmful", "noise": "harmful", "smooth": "unclear"}
    add("real-parts", "The paper's model, one part at a time",
        {p: r["verdict"] for p, r in rows.items()} == verdicts and rows["hidden"]["cost"] > 0.2 and rows["scale"]["cost"] > 0.15 and abs(rows["smooth"]["cost"]) < 1e-3, label(real["rows"]))
    add("real-backups", "The paper's model, in pairs", real["backups"] == [["ridge", "noise"]], f"found {pairs(real['backups'])}")
    add("real-smallest", "The smallest version of the paper's model", real["smallest"] == ["hidden", "scale", "ridge"], " + ".join(real["smallest"]) or "no parts")

    partners = {p: ", ".join(q for pair in real["backups"] if p in pair for q in pair if q != p) for p in rows}
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
        "comparison": {
            "row_label": "Removed part",
            "note": f"Smallest version your code found: {' + '.join(real['smallest']) or 'no parts'}.",
            "columns": [
                {"key": "cost", "label": "Accuracy lost (95% interval)", "kind": "interval", "low": "low", "high": "high", "digits": 3},
                {"key": "verdict", "label": "Verdict", "kind": "text"},
                {"key": "covers", "label": "Covered by", "kind": "text"},
            ],
            "rows": [{"name": p, "values": {"cost": r["cost"], "low": r["low"], "high": r["high"], "verdict": r["verdict"], "covers": partners[p] or "—"}} for p, r in rows.items()],
            "chosen": None,
        },
    }
