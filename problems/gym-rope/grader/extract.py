import json
import numpy as np
import solution


def _list(a):
    return np.asarray(a, dtype=np.float64).tolist()


def run_extract(seed: int = 844):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, 3, 12, 8))
    q, k = rng.normal(size=(1, 16)), rng.normal(size=(1, 16))
    before = x.copy()
    y = solution.apply_rope(x, np.arange(12))

    def score(p_q, p_k):
        a = np.asarray(solution.apply_rope(q, np.array([p_q])))
        b = np.asarray(solution.apply_rope(k, np.array([p_k])))
        return float(np.sum(a * b))

    try:
        solution.apply_rope(np.ones((2, 5)), np.arange(2))
        odd = False
    except ValueError:
        odd = True
    return {
        "full": _list(y),
        "unchanged": bool(np.array_equal(x, before)),
        "zero": _list(solution.apply_rope(x[0], np.zeros(12, dtype=int))),
        "one_token": _list(solution.apply_rope(x[:, :, 7:8], np.array([7]))),
        "scattered": _list(solution.apply_rope(x[0, 0, :3], np.array([5, 900, 2]), base=500.0)),
        "same_distance": [score(3, 1), score(40, 38), score(1002, 1000)],
        "other_distance": score(3, 2),
        "odd": odd,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
