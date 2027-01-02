import math
from fractions import Fraction

import numpy as np

N = 1500
MAIN = {"wide": (92, 44), "seeded": (52, 32), "shuffled": (41, 38), "patched": (13, 0), "pruned": (22, 71), "distilled": (30, 36)}
SPLITS = {"even": (40, 40), "close": (30, 24), "clear": (70, 30), "reversed": (30, 70), "one_sided": (9, 0), "same": (0, 0)}
SCENARIOS = {
    "main": MAIN,
    "only_luck": {"a": (52, 33), "b": (40, 35), "c": (20, 24), "d": (33, 30)},
    "too_small": {"a": (14, 0), "b": (20, 18)},
    "two_good": {"a": (80, 30), "b": (95, 30), "c": (30, 90)},
}
P_VALUES = [[0.01, 0.04, 0.03, 0.005], [0.02, 0.02, 0.02], [0.9, 0.4, 0.0001, 0.3, 0.012], [0.03]]


def _mcnemar(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


def _holm(values):
    m, order = len(values), sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * m
    for rank in range(m):
        out[order[rank]] = min(1.0, max((m - r) * values[order[r]] for r in range(rank + 1)))
    return out


def _interval_ok(got, wins, losses):
    """The gain is an average of values -1, 0 and 1, so its standard error is known."""
    gain = (wins - losses) / N
    if wins + losses == 0:
        return max(abs(v) for v in got) < 1e-12
    half = 1.96 * math.sqrt(((wins + losses) / N - gain**2) / N)
    low, high = got[1], got[2]
    # Room for random resampling, plus a row or so because gains come in steps of 1 / N.
    width_ok = abs((high - low) - 2 * half) < 0.18 * half + 1.5 / N
    return abs(got[0] - gain) < 1e-9 and width_ok and abs((high + low) / 2 - gain) < 0.12 * half + 1 / N


def _expected(changes, alpha=0.05, min_gain=0.01):
    adjusted = _holm([_mcnemar(*c) for c in changes.values()])
    gains = [(w - l) / N for w, l in changes.values()]
    verdicts = ["unclear" if p >= alpha else "better" if g > 0 else "worse" for p, g in zip(adjusted, gains)]
    good = [(g, name) for g, name, v in zip(gains, changes, verdicts) if v == "better" and g >= min_gain]
    return adjusted, gains, verdicts, max(good)[1] if good else "baseline"


def _close(got, want, tol=1e-9):
    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=1e-6, atol=tol))


def grade(payload: dict, seed: int = 733) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    show = lambda v: "[" + ", ".join(f"{x:.4f}" for x in v) + "]"
    boot = payload["boot"]
    add("boot", "Paired bootstrap interval for a gain", _interval_ok(boot, 92, 44), f"gain, low, high = {show(boot)}")
    add("boot-negative", "Interval for a loss, and for two equal models",
        _interval_ok(payload["boot_negative"], 15, 60) and _interval_ok(payload["boot_same"], 0, 0), f"{show(payload['boot_negative'])}, {show(payload['boot_same'])}")
    add("boot-rng", "The same rng seed gives the same interval", payload["boot_repeat"][0] == payload["boot_repeat"][1] and boot[1] < boot[2], "5 seeds, twice each")
    want = {k: _mcnemar(*v) for k, v in SPLITS.items()}
    got = payload["mcnemar"]
    add("mcnemar", "Exact McNemar p-values", _close([got[k] for k in SPLITS], list(want.values())), ", ".join(f"{k} {got[k]:.4f}" for k in SPLITS))
    add("mcnemar-large", "McNemar with 4,200 differing rows", _close(payload["mcnemar_large"], _mcnemar(2180, 2020)), f"got {payload['mcnemar_large']:.5f}")
    add("holm", "Holm adjustment", len(payload["holm"]) == 4 and all(_close(g, _holm(p)) for g, p in zip(payload["holm"], P_VALUES)), f"got {show(payload['holm'][0])}")

    rows_ok, verdicts_ok, choices_ok = True, True, True
    for name, changes in SCENARIOS.items():
        res = payload["scenarios"][name]
        rows = res["rows"]
        adjusted, gains, verdicts, choice = _expected(changes)
        if [r["model"] for r in rows] != list(changes):
            rows_ok = verdicts_ok = choices_ok = False
            continue
        rows_ok = rows_ok and _close([r["p"] for r in rows], adjusted) and _close([r["gain"] for r in rows], gains)
        rows_ok = rows_ok and all(_interval_ok([r["gain"], r["low"], r["high"]], *c) for r, c in zip(rows, changes.values()))
        base = [r["accuracy"] - r["gain"] for r in rows]
        rows_ok = rows_ok and max(base) - min(base) < 1e-9 and 0.8 < base[0] < 0.88
        verdicts_ok = verdicts_ok and [r["verdict"] for r in rows] == verdicts
        choices_ok = choices_ok and res["choice"] == choice
    main = payload["scenarios"]["main"]
    add("rows", "Accuracy, gain, interval and adjusted p for every candidate", rows_ok, "4 experiments")
    add("verdicts", "Verdicts", verdicts_ok, ", ".join(f"{r['model']}: {r['verdict']}" for r in main["rows"]))
    add("choice", "The final choice in each experiment", choices_ok, ", ".join(f"{k}: {v['choice']}" for k, v in payload["scenarios"].items()))
    _, _, verdicts, choice = _expected(MAIN, alpha=0.9, min_gain=0.05)
    add("settings", "alpha and min_gain are used", payload["strict"] == {"choice": choice, "verdicts": verdicts}, f"with alpha=0.9 and min_gain=0.05: {payload['strict']['choice']}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
        "comparison": {
            "columns": [
                {"key": "accuracy", "label": "Accuracy", "kind": "number", "digits": 3},
                {"key": "gain", "label": "Gain over production (95% interval)", "kind": "interval", "low": "low", "high": "high", "digits": 3},
                {"key": "p", "label": "Adjusted p", "kind": "number", "digits": 4},
                {"key": "verdict", "label": "Verdict", "kind": "text"},
            ],
            "rows": [{"name": r["model"], "values": {k: v for k, v in r.items() if k != "model"}} for r in main["rows"]],
            "chosen": main["choice"],
        },
    }
