"""In-memory training checkpoint helpers (fixed)."""
from __future__ import annotations

import copy
import numpy as np


def save_checkpoint(step: int, weights: np.ndarray, rng: np.random.Generator) -> dict:
    """Serialize step, model weights, and RNG state into a checkpoint dictionary."""
    return {
        "step": int(step),
        "weights": np.array(weights, dtype=float, copy=True),
        "rng_state": copy.deepcopy(rng.bit_generator.state),
    }


def load_checkpoint(ckpt: dict, fallback_seed: int = 0) -> tuple[int, np.ndarray, np.random.Generator]:
    """Restore step, weights, and RNG state from a checkpoint dictionary."""
    step = int(ckpt["step"])
    weights = np.array(ckpt["weights"], dtype=float, copy=True)
    rng = np.random.default_rng(fallback_seed)
    if "rng_state" not in ckpt:
        raise KeyError("checkpoint missing rng_state")
    rng.bit_generator.state = copy.deepcopy(ckpt["rng_state"])
    return step, weights, rng
