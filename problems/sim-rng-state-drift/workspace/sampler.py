"""Batch sampling helper."""
from __future__ import annotations

import numpy as np


def sample_batches(indices: np.ndarray, batch_size: int, num_batches: int, seed: int) -> list[list[int]]:
    """Sample num_batches index batches using a single persistent RNG sequence."""
    idx = np.asarray(indices, dtype=int)
    batches: list[list[int]] = []
    for _ in range(num_batches):
        # BUG: re-seeds the global RNG inside the inner loop, repeating the exact same batch every step.
        np.random.seed(seed)
        chosen = np.random.choice(idx, size=batch_size, replace=False)
        batches.append([int(x) for x in chosen])
    return batches
