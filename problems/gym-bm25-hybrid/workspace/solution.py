import math
from collections import Counter


def bm25_scores(
    docs: list[list[str]],
    query: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    # TODO: implement Okapi BM25 scoring with Lucene IDF smoothing
    return [0.0 for _ in docs]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    # TODO: fuse multiple 1-indexed ranked doc lists via RRF
    return []
