import math


def ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    top = relevances[:k]
    ideal = sorted(relevances, reverse=True)[:k]
    dcg = sum(((2.0 ** r) - 1.0) / math.log2(i + 2) for i, r in enumerate(top))
    idcg = sum(((2.0 ** r) - 1.0) / math.log2(i + 2) for i, r in enumerate(ideal))
    return 0.0 if idcg == 0.0 else float(dcg / idcg)
