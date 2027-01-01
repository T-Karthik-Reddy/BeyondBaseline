import numpy as np


def clip_grad_norm(grads: list[np.ndarray], max_norm: float):
    sq = 0.0
    for g in grads:
        sq += float(np.linalg.norm(g) ** 2)
    norm = float(np.sqrt(sq))
    coef = min(1.0, max_norm / (norm + 1e-6))
    return [np.asarray(g, dtype=np.float64) * coef for g in grads], norm
