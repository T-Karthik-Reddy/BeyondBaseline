import numpy as np


def build_index(docs: np.ndarray) -> object:
    """Starter: keep every vector exactly as it is."""
    return {"docs": docs.astype(np.float64)}


def search(index, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact search, one document at a time."""
    results = []
    for query in queries:
        scores = [float(np.dot(query, doc)) for doc in index["docs"]]
        results.append(np.argsort(scores)[::-1][:k])
    return np.array(results)
