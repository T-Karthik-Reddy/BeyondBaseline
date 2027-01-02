"""Test-set predictions of the production model and six candidates. You do not need to change this file."""
import numpy as np

# For each candidate: rows it gets right that production gets wrong, and the reverse.
CANDIDATES = {
    "wide": (92, 44),
    "seeded": (52, 32),
    "shuffled": (41, 38),
    "patched": (13, 0),
    "pruned": (22, 71),
    "distilled": (30, 36),
}


def load_predictions(seed=733, changes=CANDIDATES):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=1500)
    wrong = rng.random(1500) < 0.16
    baseline = np.where(wrong, 1 - y, y)
    candidates = {}
    for name, (fixed, broken) in changes.items():
        flip = np.concatenate([
            rng.choice(np.flatnonzero(wrong), fixed, replace=False),
            rng.choice(np.flatnonzero(~wrong), broken, replace=False),
        ])
        pred = baseline.copy()
        pred[flip] = 1 - pred[flip]
        candidates[name] = pred
    return y, baseline, candidates
