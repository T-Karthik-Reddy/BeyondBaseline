import json

import numpy as np

import compare as user
from data import load_payments
from models import MAKERS

LIMITS = {"max_ops": 150, "max_size_kb": 20, "tolerance": 0.01}


def _probe_data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal([5.0, -3.0, 100.0, 7.0], [2.0, 0.5, 30.0, 0.0], size=(90, 4)) * rng.uniform(0.2, 3.0, size=(90, 1))
    X[:, 3] = 7.0
    y = (rng.random(90) < 0.35).astype(np.float64)
    parts = np.array_split(rng.permutation(90), [20, 55])
    folds = [(np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(parts[i])) for i in range(3)]
    return X, y, folds


def _probe(log, weights):
    """A stand-in model that records what it is given."""

    class Probe:
        def __init__(self):
            self.log = {"fits": 0}
            log.append(self.log)

        def fit(self, X, y):
            self.log["fits"] += 1
            self.log["train"], self.log["labels"] = np.array(X).tolist(), np.array(y).tolist()
            self.ops, self.size_kb = len(X), 500.0 / len(X)
            return self

        def predict(self, X):
            self.log["test"] = np.array(X).tolist()
            return np.asarray(X) @ weights

    return Probe


def _rows(rows):
    return [
        {
            "model": str(r["model"]),
            "scores": [float(s) for s in r["scores"]],
            "mean": float(r["mean"]),
            "std": float(r["std"]),
            "ops": float(r["ops"]),
            "size_kb": float(r["size_kb"]),
        }
        for r in rows
    ]


def _folds(folds):
    return [[np.asarray(a).astype(int).tolist(), np.asarray(b).astype(int).tolist()] for a, b in folds]


def _choice(value):
    return None if value is None else str(value)


# Each case: rows as (name, mean, ops, size_kb), then max_ops, max_size_kb, tolerance.
CASES = [
    ([("a", 0.90, 900, 5), ("b", 0.80, 100, 5), ("c", 0.70, 10, 5)], 150, 20, 0.01),
    ([("a", 0.90, 900, 5), ("b", 0.80, 100, 5), ("c", 0.795, 10, 5)], 150, 20, 0.01),
    ([("a", 0.90, 100, 50), ("b", 0.85, 120, 5)], 150, 20, 0.01),
    ([("a", 0.90, 150, 20), ("b", 0.60, 1, 1)], 150, 20, 0.01),
    ([("a", 0.90, 900, 5), ("b", 0.80, 300, 90)], 150, 20, 0.01),
    ([("a", 0.50, 40, 5), ("b", 0.52, 40, 5), ("c", 0.53, 60, 5)], 150, 20, 0.05),
    ([("a", 0.50, 10, 5), ("b", 0.75, 20, 5), ("c", 0.90, 30, 5)], 150, 20, 0.5),
]


def run_extract(seed: int = 412):
    rng = np.random.default_rng(seed)
    users = rng.permutation(np.repeat(np.arange(23) * 7, rng.integers(1, 9, size=23).astype(np.intp)))
    out = {
        "folds": _folds(user.make_folds(users, 5, seed=3)),
        "folds_again": _folds(user.make_folds(users, 5, seed=3)),
        "folds_other": _folds(user.make_folds(users, 5, seed=4)),
    }

    X, y, folds = _probe_data(seed)
    before, logs = X.copy(), {"first": [], "second": []}
    makers = {"first": _probe(logs["first"], np.array([1.0, 0.4, -0.7, 0.0])), "second": _probe(logs["second"], np.array([0.1, -1.0, 0.5, 0.0]))}
    out["probe_rows"] = _rows(user.compare(makers, X, y, folds))
    out["probe_logs"] = logs
    out["inputs_kept"] = bool(np.array_equal(before, X))

    out["choices"] = [
        _choice(user.choose([dict(model=m, scores=[s], mean=s, std=0.0, ops=o, size_kb=k) for m, s, o, k in rows], a, b, t))
        for rows, a, b, t in CASES
    ]

    X, y, groups = load_payments(seed)
    table = user.compare(MAKERS, X, y, user.make_folds(groups, 5, seed=0))
    out["table"], out["choice"] = _rows(table), _choice(user.choose(table, **LIMITS))
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
