"""In-memory training checkpoint helpers."""
from __future__ import annotations

import copy
import numpy as np


def save_checkpoint(step: int, weights: np.ndarray, rng: np.random.Generator) -> dict:
    """Serialize step, model weights, and RNG state into a checkpoint dictionary."""
    # BUG: drops rng_state when saving the checkpoint.
    return {
        "step": int(step),
        "weights": np.array(weights, dtype=float, copy=True),
    }


def load_checkpoint(ckpt: dict, fallback_seed: int = 0) -> tuple[int, np.ndarray, np.random.Generator]:
    """Restore step, weights, and RNG state from a checkpoint dictionary."""
    step = int(ckpt["step"])
    weights = np.array(ckpt["weights"], dtype=float, copy=True)
    # BUG: silently initializes a fresh RNG instead of restoring saved state.
    rng = np.random.default_rng(fallback_seed)
    return step, weights, rng
