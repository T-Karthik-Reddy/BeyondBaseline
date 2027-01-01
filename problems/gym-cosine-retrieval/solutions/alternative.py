import numpy as np


def retrieve_topk(queries: np.ndarray, docs: np.ndarray, k: int = 3) -> np.ndarray:
    q_mag = np.sqrt(np.sum(queries * queries, axis=1, keepdims=True)) + 1e-12
    d_mag = np.sqrt(np.sum(docs * docs, axis=1, keepdims=True)) + 1e-12
    sim = (queries / q_mag) @ (docs / d_mag).T
    return np.argsort(sim, axis=1)[:, ::-1][:, :k].astype(np.int64)
