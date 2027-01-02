"""Synthetic card payments. This file is finished: you do not need to change it."""
import numpy as np

FEATURES = ["amount", "hour", "distance", "account_age", "tries", "terminal_version"]


def load_payments(seed=412):
    rng = np.random.default_rng(seed)
    users = np.repeat(np.arange(420), rng.integers(2, 8, size=420).astype(np.intp))
    n = len(users)
    habits = rng.normal(size=(420, 2))[users]
    amount, hour = rng.normal(size=n) + 0.4 * habits[:, 0], rng.uniform(-1.7, 1.7, size=n)
    distance = rng.normal(size=n) + 0.4 * habits[:, 1]
    age, tries = rng.normal(size=n), rng.normal(size=n)
    # No single feature gives fraud away. It takes two or three together.
    risk = 3.2 * (amount > 0.4) * (np.abs(hour) > 0.9) + 3.0 * (distance > 0.5) * (tries > 0.2) * (age < 0.4)
    risk += 2.2 * (amount < -0.8) * (tries > 0.5) + 1.6 * (age < -1.0) * (distance < -0.3)
    fraud = rng.random(n) < 1.0 / (1.0 + np.exp(4.3 - 1.6 * risk))
    X = [40 * amount + 90, 7 * hour + 12, 15 * distance + 30, 200 * age + 700, tries + 3, np.full(n, 7.0)]
    return np.stack(X, axis=1), fraud.astype(np.float64), users
