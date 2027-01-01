from collections import defaultdict


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    totals = defaultdict(float)
    for lst in rankings:
        for idx in range(len(lst)):
            totals[lst[idx]] += 1.0 / float(k + idx + 1)
    return sorted(totals.keys(), key=lambda d: (-totals[d], d))
