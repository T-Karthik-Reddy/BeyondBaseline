"""Training simulation entrypoint."""
from __future__ import annotations

import numpy as np

from checkpoint import load_checkpoint, save_checkpoint
from sampler import sample_batches
from splitter import split_train_val


def run_resumable_draws(total_steps: int, pause_at: int, seed: int) -> tuple[list[float], list[float]]:
    """Run total_steps RNG draws continuously and compare with pause/resume via checkpoint."""
    weights = np.zeros(4, dtype=float)

    rng_cont = np.random.default_rng(seed)
    continuous = [float(rng_cont.normal()) for _ in range(total_steps)]

    rng_res = np.random.default_rng(seed)
    resumed: list[float] = []
    for step in range(pause_at):
        resumed.append(float(rng_res.normal()))
        weights += 0.1
    ckpt = save_checkpoint(pause_at, weights, rng_res)
    _, _, rng_restored = load_checkpoint(ckpt, fallback_seed=seed)
    for _ in range(total_steps - pause_at):
        resumed.append(float(rng_restored.normal()))

    return continuous, resumed


def run_pipeline(n_samples: int = 20, val_frac: float = 0.25, batch_size: int = 4, num_batches: int = 4, seed: int = 907) -> dict:
    train_idx, val_idx = split_train_val(n_samples, val_frac, seed)
    batches = sample_batches(np.array(train_idx), batch_size=batch_size, num_batches=num_batches, seed=seed)
    continuous, resumed = run_resumable_draws(total_steps=6, pause_at=3, seed=seed)
    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "batches": batches,
        "continuous": continuous,
        "resumed": resumed,
    }
