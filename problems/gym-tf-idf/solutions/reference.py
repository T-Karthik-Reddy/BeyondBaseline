import numpy as np


def compute_tfidf(docs: list[list[str]]):
    vocab = sorted({t for d in docs for t in d})
    idx = {t: i for i, t in enumerate(vocab)}
    n, v = len(docs), len(vocab)
    tf = np.zeros((n, v), dtype=np.float64)
    df = np.zeros(v, dtype=np.float64)
    for r, d in enumerate(docs):
        for t in d:
            tf[r, idx[t]] += 1.0
        for t in set(d):
            df[idx[t]] += 1.0
    idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
    mat = tf * idf[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = np.where(norms > 0, mat / np.maximum(norms, 1e-12), 0.0)
    return mat, vocab
