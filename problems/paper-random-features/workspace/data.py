"""A small regression dataset and the exact kernel model. You do not need to change this file."""
import numpy as np


def load_data(seed=2007):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(350, 3))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.3, size=350)
    return X[:150], y[:150], X[150:], y[150:]


def exact_kernel(A, B, gamma):
    squared = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(squared, 0))


def exact_ridge_error(X, y, X_test, y_test, gamma, lam):
    """Test error of ridge regression with the exact kernel."""
    weights = np.linalg.solve(exact_kernel(X, X, gamma) + lam * np.eye(len(X)), y)
    return float(np.sqrt(np.mean((exact_kernel(X_test, X, gamma) @ weights - y_test) ** 2)))
