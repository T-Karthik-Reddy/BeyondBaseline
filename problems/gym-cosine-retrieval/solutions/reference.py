import numpy as np


def retrieve_topk(queries: np.ndarray, docs: np.ndarray, k: int = 3) -> np.ndarray:
    qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    dn = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    sim = qn @ dn.T
    return np.argsort(-sim, axis=1)[:, :k].astype(np.int64)
