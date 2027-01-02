"""The five-part model from the paper. This file is finished: you do not need to change it."""
import numpy as np

PARTS = ["hidden", "scale", "ridge", "noise", "smooth"]
SCALES = np.array([1.0, 1.0, 1.0, 6.0, 12.0])


def make_data(rng, n):
    """Three useful inputs, and two useless ones that are measured in larger units."""
    X = rng.normal(size=(n, 5))
    signal = 1.6 * X[:, 0] * X[:, 1] + 1.1 * np.abs(X[:, 2]) - 0.9
    y = (signal + rng.normal(0, 0.35, size=n) > 0).astype(np.float64)
    return X * SCALES, y


def run(parts, seed):
    """Train with only the given parts switched on. Returns test accuracy from 0 to 1."""
    parts = set(parts)
    if parts - set(PARTS):
        raise ValueError(f"unknown parts: {sorted(parts - set(PARTS))}")
    data_rng, model_rng, noise_rng = (np.random.default_rng([seed, k]) for k in range(3))
    X, y = make_data(data_rng, 110)
    X_test, y_test = make_data(data_rng, 1000)

    if "scale" in parts:  # put every input in the same units
        mean, std = X.mean(0), X.std(0)
        X, X_test = (X - mean) / std, (X_test - mean) / std
    Z, Z_test = X, X_test
    if "hidden" in parts:  # a layer of random ReLU units
        W, b = model_rng.normal(size=(5, 90)), model_rng.normal(size=90)
        Z, Z_test = np.maximum(X @ W + b, 0) / 9, np.maximum(X_test @ W + b, 0) / 9
    Z, Z_test = np.hstack([Z, np.ones((len(Z), 1))]), np.hstack([Z_test, np.ones((len(Z_test), 1))])

    target = 2 * y - 1
    if "smooth" in parts:  # label smoothing: aim for 0.9 instead of 1
        target = 0.9 * target
    penalty = 1e-8
    if "noise" in parts:  # train on 6 copies of the data with random noise added
        Z = np.vstack([Z + noise_rng.normal(0, 0.07, size=Z.shape) for _ in range(6)]) / np.sqrt(6)
        target = np.tile(target, 6) / np.sqrt(6)
    if "ridge" in parts:  # keep the weights small
        penalty = 0.5
    w = np.linalg.solve(Z.T @ Z + penalty * np.eye(Z.shape[1]), Z.T @ target)
    return float(np.mean((Z_test @ w > 0) == (y_test > 0.5)))
