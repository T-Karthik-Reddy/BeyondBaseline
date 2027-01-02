import numpy as np

from data import load_payments
from metrics import average_precision
from models import MAKERS


def make_folds(users, n_folds, seed):
    users = np.asarray(users)
    names = np.random.default_rng(seed).permutation(np.unique(users))
    folds = []
    for group in np.array_split(names, n_folds):
        in_test = np.isin(users, group)
        folds.append((np.flatnonzero(~in_test), np.flatnonzero(in_test)))
    return folds


def compare(makers, X, y, folds):
    rows = []
    for name, make in makers.items():
        scores, ops, size = [], 0, 0.0
        for train, test in folds:
            mean, std = X[train].mean(axis=0), X[train].std(axis=0)
            std = np.where(std > 0, std, 1.0)
            model = make()
            model.fit((X[train] - mean) / std, y[train])
            scores.append(average_precision(y[test], model.predict((X[test] - mean) / std)))
            ops, size = max(ops, model.ops), max(size, model.size_kb)
        rows.append({
            "model": name,
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)),
            "ops": ops,
            "size_kb": size,
        })
    return rows


def choose(rows, max_ops, max_size_kb, tolerance):
    fits = [r for r in rows if r["ops"] <= max_ops and r["size_kb"] <= max_size_kb]
    if not fits:
        return None
    best = max(r["mean"] for r in fits)
    close = [r for r in fits if r["mean"] >= best - tolerance]
    return min(close, key=lambda r: (r["ops"], -r["mean"]))["model"]


if __name__ == "__main__":
    X, y, users = load_payments()
    table = compare(MAKERS, X, y, make_folds(users, 5, seed=0))
    for row in table:
        print(f"{row['model']:15} AP {row['mean']:.3f} +/- {row['std']:.3f}   {row['ops']:4} ops   {row['size_kb']:6.2f} KB")
    print("ship:", choose(table, max_ops=150, max_size_kb=20, tolerance=0.01))
