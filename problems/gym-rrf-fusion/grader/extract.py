import json
import numpy as np
import solution


def _rankings(seed):
    rng = np.random.default_rng(seed)
    docs = [f"doc{i}" for i in range(30)]
    return [[docs[i] for i in rng.permutation(30)[:n]] for n in (18, 12, 7)]


def run_extract(seed: int = 603):
    lists = _rankings(seed)
    return {
        "k1": list(solution.rrf_fuse(lists, k=1)),
        "k10": list(solution.rrf_fuse(lists, k=10)),
        "default": list(solution.rrf_fuse(lists)),
        "single": list(solution.rrf_fuse([["zebra", "apple", "mango"]], k=10)),
        "ties": list(solution.rrf_fuse([["b", "c", "a"], ["a", "c", "b"], ["e"], ["d"]], k=2)),
        "empty": list(solution.rrf_fuse([[], ["x", "w"], []], k=10)),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
