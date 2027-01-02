"""Alternative valid checkpoint using JSON-serializable bit generator state."""
from __future__ import annotations

import copy
import json
import numpy as np


def save_checkpoint(step: int, weights: np.ndarray, rng: np.random.Generator) -> dict:
    return {
        "step": int(step),
        "weights": np.array(weights, dtype=float, copy=True).tolist(),
        "rng_state": json.loads(json.dumps(rng.bit_generator.state)),
    }


def load_checkpoint(ckpt: dict, fallback_seed: int = 0) -> tuple[int, np.ndarray, np.random.Generator]:
    rng = np.random.default_rng(fallback_seed)
    rng.bit_generator.state = copy.deepcopy(ckpt["rng_state"])
    return int(ckpt["step"]), np.asarray(ckpt["weights"], dtype=float), rng
