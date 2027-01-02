import json
import numpy as np
import solution


def _lists(seed):
    rng = np.random.default_rng(seed)
    return [[int(v) for v in rng.integers(0, 5, size=n)] for n in (6, 9, 12, 20)]


def run_extract(seed: int = 602):
    def score(rels, *k):
        return float(solution.ndcg_at_k(rels, *k))

    return {
        "at3": [score(r, 3) for r in _lists(seed)],
        "full": [score(r, len(r)) for r in _lists(seed)],
        "beyond": [score(r, 50) for r in _lists(seed)],
        "perfect": score([4, 3, 2, 2, 0], 4),
        "missed": score([0, 0, 0, 3], 2),
        "zero": [score([0, 0, 0], 3), score([], 3)],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
