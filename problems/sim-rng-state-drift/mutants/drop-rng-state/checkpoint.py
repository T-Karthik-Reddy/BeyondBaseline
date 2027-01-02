"""In-memory training checkpoint helpers (mutant: drop-rng-state)."""
from __future__ import annotations

import numpy as np


def save_checkpoint(step: int, weights: np.ndarray, rng: np.random.Generator) -> dict:
    return {
        "step": int(step),
        "weights": np.array(weights, dtype=float, copy=True),
    }


def load_checkpoint(ckpt: dict, fallback_seed: int = 0) -> tuple[int, np.ndarray, np.random.Generator]:
    step = int(ckpt["step"])
    weights = np.array(ckpt["weights"], dtype=float, copy=True)
    rng = np.random.default_rng(fallback_seed)
    return step, weights, rng
