import numpy as np


def filter_distribution(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> np.ndarray:
    # TODO: temperature scaling (<=0 greedy), top-k, top-p, renormalize
    x = np.asarray(logits, dtype=np.float64)
    return np.full_like(x, 1.0 / max(1, len(x)))
