import numpy as np


class _Splitter:
    """Sorts every feature once and reuses the order in each round."""

    def __init__(self, X):
        self.order = np.argsort(X, axis=0, kind="stable")
        self.x = np.take_along_axis(X, self.order, axis=0)
        self.allowed = self.x[:-1] < self.x[1:]
        self.count = np.arange(1, len(X))[:, None]

    def best(self, r):
        n = len(r)
        if not self.allowed.any():
            return 0, np.inf, r.mean(), r.mean()
        centered = r - r.mean()
        left = np.cumsum(centered[self.order], axis=0)[:-1]
        # With centered targets both sides have the same sum apart from the sign.
        gain = np.where(self.allowed, left ** 2 * n / (self.count * (n - self.count)), -1.0)
        f = int(np.argmax(gain.max(axis=0)))
        i = int(np.argmax(gain[:, f]))
        total = left[i, f]
        return f, (self.x[i, f] + self.x[i + 1, f]) / 2, r.mean() + total / (i + 1), r.mean() - total / (n - i - 1)


def fit_stump(X, r):
    f, threshold, left, right = _Splitter(X).best(np.asarray(r, dtype=float))
    return int(f), float(threshold), float(left), float(right)


def fit_boosting(X, y, n_rounds, lr):
    splitter = _Splitter(X)
    model = {"base": float(np.mean(y)), "trees": []}
    residual = np.asarray(y, dtype=float) - model["base"]
    for _ in range(n_rounds):
        f, threshold, left, right = splitter.best(residual)
        model["trees"].append((f, threshold, lr * left, lr * right))
        residual = residual - np.where(X[:, f] <= threshold, lr * left, lr * right)
    return model


def predict(model, X):
    parts = [np.where(X[:, f] <= t, left, right) for f, t, left, right in model["trees"]]
    return model["base"] + np.sum(parts, axis=0) if parts else np.full(len(X), model["base"])
