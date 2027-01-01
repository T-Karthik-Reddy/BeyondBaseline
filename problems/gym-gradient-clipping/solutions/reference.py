import numpy as np


def clip_grad_norm(grads: list[np.ndarray], max_norm: float):
    total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        return [g * scale for g in grads], total_norm
    return [g.copy() for g in grads], total_norm
