import numpy as np


def retrieve_topk(queries: np.ndarray, docs: np.ndarray, k: int = 3) -> np.ndarray:
    # TODO: Return (N_q, k) indices of highest cosine-similarity docs
    return np.zeros((len(queries), k), dtype=np.int64)
