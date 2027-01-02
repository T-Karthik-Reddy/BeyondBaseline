from itertools import combinations

import numpy as np

from recipe import PARTS, run
from stats import t95


def paired_interval(differences):
    # TODO: return (mean, low, high)
    return 0.0, 0.0, 0.0


def leave_one_out(run, parts, seeds):
    # TODO: use every seed, and work out the interval and the verdict
    full = run(parts, seeds[0])
    rows = []
    for part in parts:
        cost = full - run([p for p in parts if p != part], seeds[0])
        rows.append({"part": part, "cost": cost, "low": cost, "high": cost, "verdict": "needed"})
    return rows


def backups(run, parts, seeds, min_extra=0.02):
    # TODO: find the pairs that cover for each other
    return []


def smallest_version(run, parts, seeds, max_cost=0.01):
    # TODO: search every subset
    return list(parts)


if __name__ == "__main__":
    seeds = list(range(10))
    for r in leave_one_out(run, PARTS, seeds):
        print(f"without {r['part']:7} cost {r['cost']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  {r['verdict']}")
    print("cover for each other:", backups(run, PARTS, seeds))
    print("smallest good version:", smallest_version(run, PARTS, seeds))
