import numpy as np


def info_metrics(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> dict:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    mask = p > 0
    pm = p[mask]
    qm = np.clip(q[mask], eps, 1.0)
    ent = float(-np.sum(pm * np.log(pm)))
    ce = float(-np.sum(pm * np.log(qm)))
    kl = float(np.sum(pm * (np.log(pm) - np.log(qm))))
    return {"entropy": ent, "cross_entropy": ce, "kl": kl}
