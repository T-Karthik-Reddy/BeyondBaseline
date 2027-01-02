import numpy as np

MAX_OPS, MAX_SIZE_KB, TOLERANCE = 150, 20, 0.01

CASES = [
    ([("a", 0.90, 900, 5), ("b", 0.80, 100, 5), ("c", 0.70, 10, 5)], 150, 20, 0.01),
    ([("a", 0.90, 900, 5), ("b", 0.80, 100, 5), ("c", 0.795, 10, 5)], 150, 20, 0.01),
    ([("a", 0.90, 100, 50), ("b", 0.85, 120, 5)], 150, 20, 0.01),
    ([("a", 0.90, 150, 20), ("b", 0.60, 1, 1)], 150, 20, 0.01),
    ([("a", 0.90, 900, 5), ("b", 0.80, 300, 90)], 150, 20, 0.01),
    ([("a", 0.50, 40, 5), ("b", 0.52, 40, 5), ("c", 0.53, 60, 5)], 150, 20, 0.05),
    ([("a", 0.50, 10, 5), ("b", 0.75, 20, 5), ("c", 0.90, 30, 5)], 150, 20, 0.5),
]


def _probe_data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal([5.0, -3.0, 100.0, 7.0], [2.0, 0.5, 30.0, 0.0], size=(90, 4)) * rng.uniform(0.2, 3.0, size=(90, 1))
    X[:, 3] = 7.0
    y = (rng.random(90) < 0.35).astype(np.float64)
    parts = np.array_split(rng.permutation(90), [20, 55])
    folds = [(np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(parts[i])) for i in range(3)]
    return X, y, folds


def _average_precision(y, scores):
    order = np.argsort(-scores)
    hits = np.cumsum(y[order])
    return float(np.sum(y[order] * hits / np.arange(1, len(y) + 1)) / y.sum())


def _pick(rows, max_ops, max_size_kb, tolerance):
    fits = [r for r in rows if r[2] <= max_ops and r[3] <= max_size_kb]
    close = [r for r in fits if r[1] >= max(f[1] for f in fits) - tolerance]
    return sorted(close, key=lambda r: (r[2], -r[1]))[0][0] if close else None


def _close(got, want, tol=1e-8):
    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return g.shape == w.shape and bool(np.allclose(g, w, rtol=tol, atol=tol))


def grade(payload: dict, seed: int = 412) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    rng = np.random.default_rng(seed)
    users = rng.permutation(np.repeat(np.arange(23) * 7, rng.integers(1, 9, size=23).astype(np.intp)))
    folds, rows = payload["folds"], list(range(len(users)))
    once = len(folds) == 5 and sorted(r for _, test in folds for r in test) == rows
    add("cover", "Each row is tested once and trained on in the other folds", once and all(sorted(a + b) == rows for a, b in folds), f"{len(folds)} folds, {len(rows)} rows")
    in_range = all(0 <= r < len(rows) for a, b in folds for r in a + b)
    shared = [len(set(users[a]) & set(users[b])) for a, b in folds] if in_range else [-1]
    add("groups", "No user is in both parts of a fold", in_range and once and not any(shared), f"shared users per fold: {shared}")
    sizes = [len(set(users[b])) for _, b in folds] if in_range else []
    tests = lambda key: sorted(sorted(b) for _, b in payload[key])
    add("shuffle", "Folds are even, and depend on the seed",
        once and bool(sizes) and max(sizes) - min(sizes) <= 1 and tests("folds") == tests("folds_again") and tests("folds") != tests("folds_other"),
        f"users per fold: {sizes}")

    X, y, splits = _probe_data(seed)
    logs, table = payload["probe_logs"], payload["probe_rows"]
    fresh = all(len(logs[m]) == 3 and all(x["fits"] == 1 for x in logs[m]) for m in ("first", "second"))
    add("fresh", "A new model is trained for every fold", fresh, f"models created: {[len(logs[m]) for m in ('first', 'second')]}, folds: 3")
    scaled = fresh
    want = {"first": [], "second": []}
    for i, (train, test) in enumerate(splits):
        mean, std = X[train].mean(0), X[train].std(0)
        std[std < 1e-12] = 1.0
        A, B = (X[train] - mean) / std, (X[test] - mean) / std
        for name, weights in (("first", [1.0, 0.4, -0.7, 0.0]), ("second", [0.1, -1.0, 0.5, 0.0])):
            want[name].append(_average_precision(y[test], B @ np.array(weights)))
            if fresh:
                log = logs[name][i]
                scaled = scaled and _close(log["train"], A) and _close(log["labels"], y[train]) and _close(log.get("test", []), B)
    add("scaling", "Features are scaled with the training rows only", scaled, "compared with the exact rows each model should receive")
    ordered = [r["model"] for r in table] == ["first", "second"]
    add("scores", "Average precision on each test fold", ordered and all(_close(r["scores"], want[r["model"]]) for r in table), f"got {[[round(s, 3) for s in r['scores']] for r in table]}")
    add("summary", "Mean, standard deviation, ops and size",
        ordered and all(
            _close([r["mean"], r["std"], r["ops"], r["size_kb"]], [np.mean(want[r["model"]]), np.std(want[r["model"]], ddof=1), 70, 500.0 / 55])
            for r in table),
        f"got {[[round(r[k], 3) for k in ('mean', 'std', 'ops', 'size_kb')] for r in table]}")
    add("inputs", "X is not modified", payload["inputs_kept"] is True, "compared before and after the call")

    right = [_pick(*case) for case in CASES]
    add("choose", "The choice follows the three rules", payload["choices"] == right, f"got {payload['choices']}, expected {right}")
    final = payload["table"]
    names = [r["model"] for r in final]
    consistent = _pick([(r["model"], r["mean"], r["ops"], r["size_kb"]) for r in final], MAX_OPS, MAX_SIZE_KB, TOLERANCE)
    add("ship", "The model that should ship", names == ["logistic", "single-tree", "small-boosting", "large-boosting"] and payload["choice"] == consistent == "small-boosting",
        f"you chose {payload['choice']}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
        "comparison": {
            "columns": [
                {"key": "mean", "label": "Average precision", "kind": "bar", "digits": 3},
                {"key": "std", "label": "Std over folds", "kind": "number", "digits": 3},
                {"key": "ops", "label": "Ops per prediction", "kind": "number", "digits": 0, "limit": MAX_OPS},
                {"key": "size_kb", "label": "Size (KB)", "kind": "number", "digits": 1, "limit": MAX_SIZE_KB},
            ],
            "rows": [{"name": r["model"], "values": {k: r[k] for k in ("mean", "std", "ops", "size_kb")}} for r in final],
            "chosen": payload["choice"],
        },
    }
