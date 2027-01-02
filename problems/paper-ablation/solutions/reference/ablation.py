from itertools import combinations

import numpy as np

from recipe import PARTS, run
from stats import t95


def paired_interval(differences):
    d = np.asarray(differences, dtype=np.float64)
    mean = float(d.mean())
    half = float(t95(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return mean, mean - half, mean + half


def _scorer(run, parts, seeds):
    """Returns without(*removed): one score per seed, each version trained only once."""
    cache = {}

    def without(*removed):
        kept = tuple(p for p in parts if p not in removed)
        if kept not in cache:
            cache[kept] = np.array([run(list(kept), s) for s in seeds], dtype=np.float64)
        return cache[kept]

    return without


def leave_one_out(run, parts, seeds):
    without = _scorer(run, parts, seeds)
    rows = []
    for part in parts:
        cost, low, high = paired_interval(without() - without(part))
        verdict = "needed" if low > 0 else "harmful" if high < 0 else "unclear"
        rows.append({"part": part, "cost": cost, "low": low, "high": high, "verdict": verdict})
    return rows


def backups(run, parts, seeds, min_extra=0.02):
    without = _scorer(run, parts, seeds)
    found = []
    for a, b in combinations(parts, 2):
        extra = without(a) + without(b) - without() - without(a, b)
        if paired_interval(extra)[1] > min_extra:
            found.append((a, b))
    return found


def smallest_version(run, parts, seeds, max_cost=0.01):
    without = _scorer(run, parts, seeds)
    for size in range(len(parts) + 1):
        good = []
        for kept in combinations(parts, size):
            cost = float(np.mean(without() - without(*[p for p in parts if p not in kept])))
            if cost <= max_cost:
                good.append((cost, list(kept)))
        if good:
            return min(good, key=lambda g: g[0])[1]
    return list(parts)


if __name__ == "__main__":
    seeds = list(range(10))
    for r in leave_one_out(run, PARTS, seeds):
        print(f"without {r['part']:7} cost {r['cost']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  {r['verdict']}")
    print("cover for each other:", backups(run, PARTS, seeds))
    print("smallest good version:", smallest_version(run, PARTS, seeds))
