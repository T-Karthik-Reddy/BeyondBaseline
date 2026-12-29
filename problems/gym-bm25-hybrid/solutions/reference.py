import math
from collections import Counter


def bm25_scores(
    docs: list[list[str]],
    query: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(len(d) for d in docs) / n
    doc_tfs = [Counter(d) for d in docs]
    df: Counter[str] = Counter()
    for tf in doc_tfs:
        for term in tf:
            df[term] += 1

    scores: list[float] = []
    for doc, tf in zip(docs, doc_tfs):
        dl = len(doc)
        if dl == 0 or avgdl == 0:
            scores.append(0.0)
            continue
        denom_norm = k1 * (1.0 - b + b * (dl / avgdl))
        s = 0.0
        for term in query:
            f = tf.get(term, 0)
            if f == 0:
                continue
            df_t = df.get(term, 0)
            idf = math.log((n - df_t + 0.5) / (df_t + 0.5) + 1.0)
            s += idf * (f * (k1 + 1.0)) / (f + denom_norm)
        scores.append(float(s))
    return scores


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank_idx, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.keys(), key=lambda d: (-scores[d], d))
