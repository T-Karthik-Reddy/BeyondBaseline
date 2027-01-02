import math

import numpy as np

TINY = [[0.0, 0.0, 0.0], [0.4, -0.3, 0.1], [1.0, 0.5, -1.0], [-1.2, 0.8, 0.6]]
SIZES, GAMMA, LAM = [32, 64, 128, 256, 512], 0.1, 0.3
RATES = [
    {"sizes": [10, 100, 1000], "means": [1.0, 0.1, 0.01]},
    {"sizes": [32, 64, 128, 256], "means": [0.3, 0.25, 0.11, 0.1]},
    {"sizes": [8, 512, 1024], "means": [0.5, 0.2, 0.7]},
]
# Made-up results: [kernel error and se] for each variant, then the model's errors and the exact error.
GOOD = [0.2, 0.1414, 0.1, 0.0707]
CLAIMS = {
    "all hold": [GOOD, GOOD, 0.01, [0.9, 0.7, 0.6, 0.52], 0.5],
    "phase too slow": [[0.2, 0.17, 0.15, 0.13], GOOD, 0.1, [0.9, 0.7, 0.6, 0.51], 0.5],
    "paired too fast": [GOOD, [0.2, 0.1, 0.05, 0.025], 0.1, [0.9, 0.7, 0.6, 0.51], 0.5],
    "model misses": [GOOD, GOOD, 0.01, [0.9, 0.5, 0.51, 0.53], 0.5],
    "model beats exact": [GOOD, GOOD, 0.01, [0.9, 0.7, 0.6, 0.45], 0.5],
    "one size differs": [GOOD, [0.2, 0.1414, 0.125, 0.0707], 0.008, [0.9, 0.7, 0.6, 0.6], 0.5],
    "within the noise": [GOOD, [0.225, 0.1414, 0.1, 0.0707], 0.01, [0.9, 0.7, 0.6, 0.5], 0.5],
    "paired is worse": [GOOD, [0.26, 0.184, 0.13, 0.092], 0.004, [0.9, 0.7, 0.6, 0.5], 0.5],
}


def claim_rows(means, se):
    return [{"n_features": 32 * 2**i, "mean": m, "se": se} for i, m in enumerate(means)]


def noisy_score(n_features, rng):
    return 3 / n_features**0.5 + 0.2 * rng.random()


def _data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(350, 3))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.3, size=350)
    return X[:150], y[:150], X[150:], y[150:]


def _kernel(A, B, gamma):
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))


def _exact_error(data, lam):
    X, y, X_test, y_test = data
    w = np.linalg.solve(_kernel(X, X, GAMMA) + lam * np.eye(len(X)), y)
    return float(np.sqrt(np.mean((_kernel(X_test, X, GAMMA) @ w - y_test) ** 2)))


def _variance(k, n_features, variant):
    """Variance of z(x) . z(y) around the true kernel value k."""
    spread = (1 - k**2) ** 2
    return spread / n_features if variant == "paired" else (spread + 1) / (2 * n_features)


def _error(X, gamma, n_features, variant):
    k = _kernel(X, X, gamma)[np.triu_indices(len(X), 1)]
    return math.sqrt(_variance(k, n_features, variant).mean())


def _rate(sizes, means):
    return float(np.polyfit(np.log(sizes), np.log(means), 1)[0])


def _verdicts(phase, paired, model, exact):
    rate = lambda rows: _rate([r["n_features"] for r in rows], [r["mean"] for r in rows])
    return {
        "rate": all(-0.6 <= rate(rows) <= -0.4 for rows in (phase, paired)),
        "model": model[-1]["mean"] <= 1.05 * exact,
        "same_accuracy": all(abs(a["mean"] - b["mean"]) <= 2 * math.hypot(a["se"], b["se"]) for a, b in zip(phase, paired)),
    }


def _close(got, want):
    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=1e-6, atol=1e-9))


def grade(payload: dict, seed: int = 2007) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    data, tiny = _data(seed), np.array(TINY)
    variants = ("phase", "paired")
    limit = math.sqrt(2 / 24) + 1e-9
    add("shape", "Feature shape and size", all(payload["shapes"][v] == [40, 24] and 0 < payload["largest"][v] <= limit for v in variants), f"phase {payload['shapes']['phase']}, paired {payload['shapes']['paired']}")
    add("paired", "Paired features give every row length 1", _close(payload["norms"]["paired"], np.ones(40)) and not _close(payload["norms"]["phase"], np.ones(40)), f"first row: {payload['norms']['paired'][0]:.4f}")
    for v in variants:
        worst = 0.0
        for gamma in (0.1, 1.5):
            k = _kernel(tiny, tiny, gamma)
            sd = np.sqrt(_variance(k, 64, v) / 150)
            worst = max(worst, float((np.abs(np.array(payload["kernel"][v][str(gamma)]) - k) / (sd + 1e-6)).max()))
        add(f"kernel-{v}", f"The {v} version averages out to the kernel", worst < 4.5, f"furthest entry is {worst:.1f} standard errors away")

    ok, notes = True, []
    for v in variants:
        for d in (16, 64):
            got = math.sqrt(np.mean(np.square(payload["tiny_error"][v][str(d)])))
            want = _error(tiny, 0.4, d, v)
            ok = ok and abs(got / want - 1) < 0.1
            notes.append(f"{v} {d}: {got:.3f} (theory {want:.3f})")
        ok = ok and payload["repeat"][v][0] == payload["repeat"][v][1]
    add("kernel-error", "Kernel error over pairs of different rows", ok, ", ".join(notes))

    want = []
    for size in (16, 100, 900):
        values = np.array([noisy_score(size, np.random.default_rng(s)) for s in (3, 1, 4, 15, 9)])
        want.append([size, values.mean(), values.std(ddof=1) / math.sqrt(5)])
    got = [[r["n_features"], r["mean"], r["se"]] for r in payload["measure"]]
    add("measure", "Mean and standard error over seeds", _close(got, want), ", ".join(f"{g[0]}: {g[1]:.3f} ± {g[2]:.3f}" for g in got))
    add("rate", "Slope on a log-log scale", _close(payload["rates"], [_rate(c["sizes"], c["means"]) for c in RATES]), ", ".join(f"{r:.3f}" for r in payload["rates"]))

    real = payload["real"]
    exact, strong = _exact_error(data, LAM), _exact_error(data, 40.0)
    last, got_strong, few = real["model"][-1]["mean"], float(np.mean(payload["ridge"]["strong"])), float(np.mean(payload["ridge"]["few"]))
    add("ridge", "The linear model approaches the exact kernel model",
        0.94 < last / exact < 1.1 and 0.97 < got_strong / strong < 1.03 and few > 1.1 * exact,
        f"512 features: {last:.3f} (exact {exact:.3f}); lam=40: {got_strong:.3f} (exact {strong:.3f}); 8 features: {few:.3f}")

    wrong = []
    for name, (phase, paired, se, model, exact_error) in CLAIMS.items():
        if payload["claims"][name] != _verdicts(claim_rows(phase, se), claim_rows(paired, se), claim_rows(model, 0.01), exact_error):
            wrong.append(name)
    add("claims", "Claims judged correctly on made-up results", not wrong, f"wrong for: {', '.join(wrong)}" if wrong else f"{len(CLAIMS)} sets of results")

    fits = all([r["n_features"] for r in real[k]] == SIZES for k in ("phase", "paired", "model"))
    fits = fits and all(abs(r["mean"] / _error(data[0], GAMMA, r["n_features"], v) - 1) < 0.3 for v in variants for r in real[v])
    label = lambda ok: "holds" if ok else "does not hold"
    c = real["claims"]
    verdict = f"rate {label(c['rate'])}, linear model {label(c['model'])}, same accuracy {label(c['same_accuracy'])}"
    add("real", "The full experiment, and its verdicts", fits and c == _verdicts(real["phase"], real["paired"], real["model"], exact), verdict)

    widest = max(r["mean"] for v in variants for r in real[v])
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
        "comparison": {
            "row_label": "Features",
            "note": f"Your verdicts: {verdict}. Slopes: phase {real['slopes'][0]:.2f}, paired {real['slopes'][1]:.2f}. The exact kernel model has a test error of {exact:.3f}.",
            "columns": [
                {"key": "phase", "label": "Kernel error, phase", "kind": "bar", "digits": 3, "max": widest},
                {"key": "paired", "label": "Kernel error, paired", "kind": "bar", "digits": 3, "max": widest},
                {"key": "model", "label": "Test error", "kind": "number", "digits": 3},
            ],
            "rows": [
                {"name": str(a["n_features"]), "values": {"phase": a["mean"], "paired": b["mean"], "model": m["mean"]}}
                for a, b, m in zip(real["phase"], real["paired"], real["model"])
            ],
            "chosen": None,
        },
    }
