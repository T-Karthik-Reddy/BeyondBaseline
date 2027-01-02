import math
import statistics

import numpy as np

from data import exact_kernel, exact_ridge_error, load_data


def fourier_features(X, n_features, gamma, rng, variant):
    Z = np.empty((len(X), n_features))
    scale = math.sqrt(2 / n_features)
    if variant == "phase":
        for j in range(n_features):
            w = math.sqrt(2 * gamma) * rng.standard_normal(X.shape[1])
            Z[:, j] = scale * np.cos(X @ w + 2 * math.pi * rng.random())
    else:
        for j in range(0, n_features, 2):
            w = math.sqrt(2 * gamma) * rng.standard_normal(X.shape[1])
            Z[:, j], Z[:, j + 1] = scale * np.sin(X @ w), scale * np.cos(X @ w)
    return Z


def kernel_error(X, n_features, gamma, rng, variant):
    Z = fourier_features(X, n_features, gamma, rng, variant)
    squared = (Z @ Z.T - exact_kernel(X, X, gamma)) ** 2
    n = len(X)
    return math.sqrt((squared.sum() - np.trace(squared)) / (n * (n - 1)))


def measure(score, sizes, seeds):
    rows = []
    for size in sizes:
        values = [float(score(size, np.random.default_rng(seed))) for seed in seeds]
        rows.append({"n_features": size, "mean": statistics.fmean(values), "se": statistics.stdev(values) / math.sqrt(len(values))})
    return rows


def fit_rate(rows):
    sizes, errors = zip(*((r["n_features"], r["mean"]) for r in rows))
    return float(np.polyfit(np.log(sizes), np.log(errors), 1)[0])


def ridge_error(X, y, X_test, y_test, n_features, gamma, lam, rng):
    Z = fourier_features(np.concatenate([X, X_test]), n_features, gamma, rng, "paired")
    train, test = np.split(Z, [len(X)])
    # The same answer from an n by n system, which is smaller when there are many features.
    weights = train.T @ np.linalg.solve(train @ train.T + lam * np.eye(len(X)), y)
    return math.sqrt(np.mean((test @ weights - y_test) ** 2))


def check_claims(phase, paired, model, exact_error):
    slopes = [fit_rate(phase), fit_rate(paired)]
    same = True
    for a, b in zip(phase, paired):
        if abs(a["mean"] - b["mean"]) > 2 * math.sqrt(a["se"] ** 2 + b["se"] ** 2):
            same = False
    return {"rate": min(slopes) >= -0.6 and max(slopes) <= -0.4, "model": model[-1]["mean"] / exact_error <= 1.05, "same_accuracy": same}
