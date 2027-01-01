import numpy as np


def info_metrics(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> dict:
    ps = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    qs = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    ent = float(-np.sum(np.where(p > 0, p * np.log(ps), 0.0)))
    ce = float(-np.sum(np.where(p > 0, p * np.log(qs), 0.0)))
    return {"entropy": ent, "cross_entropy": ce, "kl": ce - ent}
