import statistics
from functools import lru_cache

from recipe import PARTS, run
from stats import t95


def paired_interval(differences):
    d = [float(v) for v in differences]
    mean = sum(d) / len(d)
    half = t95(len(d) - 1) * statistics.stdev(d) / len(d) ** 0.5
    return mean, mean - half, mean + half


def leave_one_out(run, parts, seeds):
    full = [run(list(parts), s) for s in seeds]
    rows = []
    for part in parts:
        kept = [p for p in parts if p != part]
        cost, low, high = paired_interval([f - run(kept, s) for f, s in zip(full, seeds)])
        verdict = "unclear"
        if low > 0:
            verdict = "needed"
        elif high < 0:
            verdict = "harmful"
        rows.append({"part": part, "cost": cost, "low": low, "high": high, "verdict": verdict})
    return rows


def backups(run, parts, seeds, min_extra=0.02):
    @lru_cache(maxsize=None)
    def score(removed, seed):
        return run([p for p in parts if p not in removed], seed)

    def cost(removed, seed):
        return score(frozenset(), seed) - score(frozenset(removed), seed)

    found = []
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            extra = [cost([a, b], s) - cost([a], s) - cost([b], s) for s in seeds]
            if paired_interval(extra)[1] > min_extra:
                found.append((a, b))
    return found


def smallest_version(run, parts, seeds, max_cost=0.01):
    full = sum(run(list(parts), s) for s in seeds) / len(seeds)
    options = []
    for mask in range(2 ** len(parts)):
        kept = [p for i, p in enumerate(parts) if mask >> i & 1]
        cost = full - sum(run(kept, s) for s in seeds) / len(seeds)
        if cost <= max_cost or len(kept) == len(parts):
            options.append((len(kept), cost, kept))
    return min(options)[2]


if __name__ == "__main__":
    print(leave_one_out(run, PARTS, list(range(10))))
