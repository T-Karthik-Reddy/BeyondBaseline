import numpy as np


def build_index(docs: np.ndarray) -> object:
    _, _, vt = np.linalg.svd(docs, full_matrices=False)
    axes = vt[:15].astype(np.float32)
    projected = docs @ axes.T
    scale = (np.abs(projected).max(axis=0) / 127.0).astype(np.float32)
    return {"codes": np.round(projected / scale).astype(np.int8), "axes": axes, "scale": scale}


def search(index, queries: np.ndarray, k: int) -> np.ndarray:
    q = (queries @ index["axes"].T) * index["scale"]
    scores = q.astype(np.float32) @ index["codes"].astype(np.float32).T
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)
