"""A small regression dataset. This file is correct; do not change it."""
import numpy as np


def make_task(seed=0, n=50, d=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = X @ rng.normal(size=d) + rng.normal(scale=0.1, size=n)
    return X, y
