import numpy as np


def build_index(docs: np.ndarray) -> object:
    """Keep all dimensions and only shrink the numbers."""
    scale = float(np.abs(docs).max() / 127.0)
    return np.round(docs / scale).astype(np.int8)


def search(index, queries: np.ndarray, k: int) -> np.ndarray:
    scores = queries.astype(np.float32) @ index.astype(np.float32).T
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)
