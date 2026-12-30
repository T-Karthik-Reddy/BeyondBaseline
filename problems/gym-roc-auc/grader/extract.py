import json
import numpy as np
import solution


def _both(y, s):
    return [float(solution.roc_auc(y, s)), float(solution.average_precision(y, s))]


def _raises(fn, y, s):
    try:
        fn(y, s)
    except ValueError:
        return True
    return False


def run_extract(seed: int = 811):
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.3).astype(int)
    distinct = rng.normal(size=300) + y
    tied = np.round(distinct, 0)
    order = np.argsort(-y, kind="stable")
    big_y = (rng.random(40000) < 0.5).astype(int)
    big_s = np.round(rng.normal(size=40000) + 0.5 * big_y, 2)
    s3 = np.array([0.1, 0.4, 0.8])
    return {
        "distinct": _both(y, distinct),
        "tied": _both(y, tied),
        "positives_first": _both(y[order], tied[order]),
        "positives_last": _both(y[order[::-1]], tied[order[::-1]]),
        "all_equal": _both(y, np.full(300, 0.7)),
        "perfect": _both(y, y * 1.0),
        "reversed": _both(y, -distinct),
        "large": _both(big_y, big_s),
        "raises": [
            _raises(solution.roc_auc, np.ones(3, dtype=int), s3),
            _raises(solution.roc_auc, np.zeros(3, dtype=int), s3),
            _raises(solution.average_precision, np.zeros(3, dtype=int), s3),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
