import numpy as np


def ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    rel = np.asarray(relevances, dtype=np.float64)[:k]
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    dcg = float(np.sum((np.power(2.0, rel) - 1.0) / discounts))
    ideal = np.sort(np.asarray(relevances, dtype=np.float64))[::-1][:k]
    idcg = float(np.sum((np.power(2.0, ideal) - 1.0) / discounts))
    return 0.0 if idcg == 0.0 else dcg / idcg
