"""Alternative valid batch sampler using np.random.RandomState outside loop."""
from __future__ import annotations

import numpy as np


def sample_batches(indices: np.ndarray, batch_size: int, num_batches: int, seed: int) -> list[list[int]]:
    idx = np.asarray(indices, dtype=int)
    rng = np.random.RandomState(seed)
    out: list[list[int]] = []
    for _ in range(num_batches):
        out.append([int(x) for x in rng.choice(idx, size=batch_size, replace=False)])
    return out
