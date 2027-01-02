"""Batch sampling helper (mutant: reseed-inner-loop)."""
from __future__ import annotations

import numpy as np


def sample_batches(indices: np.ndarray, batch_size: int, num_batches: int, seed: int) -> list[list[int]]:
    idx = np.asarray(indices, dtype=int)
    batches: list[list[int]] = []
    for _ in range(num_batches):
        np.random.seed(seed)
        chosen = np.random.choice(idx, size=batch_size, replace=False)
        batches.append([int(x) for x in chosen])
    return batches
