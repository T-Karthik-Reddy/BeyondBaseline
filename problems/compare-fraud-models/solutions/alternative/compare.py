import random
import statistics

import numpy as np

from metrics import average_precision


def make_folds(users, n_folds, seed):
    """Deal the shuffled users out like cards."""
    names = sorted(set(int(u) for u in users))
    random.Random(seed).shuffle(names)
    fold_of = {name: i % n_folds for i, name in enumerate(names)}
    row_fold = np.array([fold_of[int(u)] for u in users])
    return [(np.where(row_fold != k)[0], np.where(row_fold == k)[0]) for k in range(n_folds)]


def compare(makers, X, y, folds):
    prepared = []
    for train, test in folds:
        center = X[train].mean(0)
        spread = X[train].std(0)
        spread[spread == 0] = 1.0
        prepared.append(((X[train] - center) / spread, y[train], (X[test] - center) / spread, y[test]))
    table = []
    for name in makers:
        fitted = []
        for X_train, y_train, _, _ in prepared:
            model = makers[name]()
            model.fit(X_train.copy(), y_train)
            fitted.append(model)
        scores = [average_precision(part[3], m.predict(part[2].copy())) for part, m in zip(prepared, fitted)]
        table.append(dict(model=name, scores=scores, mean=statistics.fmean(scores), std=statistics.stdev(scores),
                          ops=max(m.ops for m in fitted), size_kb=max(m.size_kb for m in fitted)))
    return table


def choose(rows, max_ops, max_size_kb, tolerance):
    allowed = sorted((r for r in rows if r["ops"] <= max_ops and r["size_kb"] <= max_size_kb), key=lambda r: -r["mean"])
    pick = None
    for row in allowed:
        if row["mean"] >= allowed[0]["mean"] - tolerance and (pick is None or row["ops"] < pick["ops"]):
            pick = row
    return pick["model"] if pick else None
