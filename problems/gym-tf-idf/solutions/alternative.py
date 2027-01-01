import math, numpy as np
from collections import Counter


def compute_tfidf(docs: list[list[str]]):
    vocab = sorted(set(tok for doc in docs for tok in doc))
    n = len(docs)
    df = {t: sum(1 for doc in docs if t in doc) for t in vocab}
    rows = []
    for doc in docs:
        c = Counter(doc)
        vec = np.array([c[t] * (math.log((1 + n) / (1 + df[t])) + 1.0) for t in vocab], dtype=np.float64)
        nm = float(np.linalg.norm(vec))
        rows.append(vec / nm if nm > 0 else vec)
    return np.vstack(rows), vocab
