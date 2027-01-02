import numpy as np

from data import load_payments
from metrics import average_precision
from models import MAKERS


def make_folds(users, n_folds, seed):
    # TODO: keep each user's rows together
    rows = np.arange(len(users))
    return [(rows, rows) for _ in range(n_folds)]


def compare(makers, X, y, folds):
    # TODO: train a new model per fold and score it on the test rows
    return [{"model": name, "scores": [], "mean": 0.0, "std": 0.0, "ops": 0, "size_kb": 0.0} for name in makers]


def choose(rows, max_ops, max_size_kb, tolerance):
    # TODO: the highest score is not always the right answer
    return max(rows, key=lambda row: row["mean"])["model"]


if __name__ == "__main__":
    X, y, users = load_payments()
    table = compare(MAKERS, X, y, make_folds(users, 5, seed=0))
    for row in table:
        print(f"{row['model']:15} AP {row['mean']:.3f} +/- {row['std']:.3f}   {row['ops']:4} ops   {row['size_kb']:6.2f} KB")
    print("ship:", choose(table, max_ops=150, max_size_kb=20, tolerance=0.01))
