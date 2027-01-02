"""Four fraud models. This file is finished: you do not need to change it."""
import numpy as np


class Logistic:
    """A linear model. Fast and small, but it cannot learn that two features matter together."""

    def fit(self, X, y):
        A = np.hstack([X, np.ones((len(X), 1))])
        self.w = np.zeros(A.shape[1])
        for _ in range(300):
            p = 1.0 / (1.0 + np.exp(-np.clip(A @ self.w, -30, 30)))
            self.w -= 0.5 * (A.T @ (p - y) / len(y) + 1e-3 * self.w)
        self.ops = 2 * len(self.w)
        self.size_kb = self.w.nbytes / 1024
        return self

    def predict(self, X):
        return np.hstack([X, np.ones((len(X), 1))]) @ self.w


class Boosting:
    """Small decision trees added one after another. With n_trees=1 it is a single tree."""

    def __init__(self, n_trees, depth, rate):
        self.n_trees, self.depth, self.rate = n_trees, depth, rate

    def fit(self, X, y):
        self.cuts = np.quantile(X, np.linspace(0, 1, 18)[1:-1], axis=0)
        bins = self._bin(X)
        self.trees, score = [], np.zeros(len(y))
        for _ in range(self.n_trees):
            p = 1.0 / (1.0 + np.exp(-score))
            tree = self._grow(bins, y - p, p * (1 - p))
            self.trees.append(tree)
            score += self.rate * self._walk(tree, bins)
        self.ops = self.n_trees * (self.depth + 1)
        self.size_kb = self.n_trees * (2 ** (self.depth + 1) - 1) * 12 / 1024
        return self

    def predict(self, X):
        bins = self._bin(X)
        return sum(self.rate * self._walk(tree, bins) for tree in self.trees)

    def _bin(self, X):
        columns = [np.searchsorted(self.cuts[:, j], X[:, j]) for j in range(X.shape[1])]
        return np.stack(columns, axis=1).astype(np.intp)

    def _grow(self, bins, grad, hess):
        n_bins, splits = len(self.cuts) + 1, []
        node = np.zeros(len(bins), dtype=np.intp)
        for level in range(self.depth):
            width, best = 2**level, None
            for j in range(bins.shape[1]):
                cell = node * n_bins + bins[:, j]
                g = np.bincount(cell, grad, width * n_bins).reshape(width, n_bins).cumsum(1)
                h = np.bincount(cell, hess, width * n_bins).reshape(width, n_bins).cumsum(1)
                gain = g**2 / (h + 1.0) + (g[:, -1:] - g) ** 2 / (h[:, -1:] - h + 1.0)
                at = gain.argmax(1)
                top = gain[np.arange(width), at]
                if best is None:
                    best = [top.copy(), np.full(width, j), at.copy()]
                else:
                    better = top > best[0] + 1e-12
                    best[0][better], best[1][better], best[2][better] = top[better], j, at[better]
            splits.append((best[1], best[2]))
            node = 2 * node + (bins[np.arange(len(bins)), best[1][node]] > best[2][node])
        leaves = 2**self.depth
        values = np.bincount(node, grad, leaves) / (np.bincount(node, hess, leaves) + 1.0)
        return splits, values

    def _walk(self, tree, bins):
        splits, values = tree
        node = np.zeros(len(bins), dtype=np.intp)
        for feature, cut in splits:
            node = 2 * node + (bins[np.arange(len(bins)), feature[node]] > cut[node])
        return values[node]


MAKERS = {
    "logistic": Logistic,
    "single-tree": lambda: Boosting(n_trees=1, depth=4, rate=1.0),
    "small-boosting": lambda: Boosting(n_trees=12, depth=2, rate=0.5),
    "large-boosting": lambda: Boosting(n_trees=100, depth=3, rate=0.12),
}
