import json
import numpy as np
import solution


def run_extract(seed: int = 403):
    rng = np.random.default_rng(seed)
    g_empty = float(solution.gini_impurity(np.array([], dtype=np.int64)))
    g_pure = float(solution.gini_impurity(np.array([2, 2, 2, 2], dtype=np.int64)))
    g_bal = float(solution.gini_impurity(np.array([0, 0, 1, 1], dtype=np.int64)))
    g_3 = float(solution.gini_impurity(np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)))

    # Dataset where feature 1 cleanly separates classes at threshold ~2.5
    X = np.column_stack([
        rng.normal(0, 1, size=20),
        np.concatenate([rng.uniform(0.0, 2.0, size=10), rng.uniform(3.0, 5.0, size=10)]),
        rng.normal(10, 5, size=20),
    ])
    y = np.concatenate([np.zeros(10, dtype=np.int64), np.ones(10, dtype=np.int64)])
    feat, thr, gain = solution.find_best_split(X, y)

    # Pure node edge case
    p_feat, p_thr, p_gain = solution.find_best_split(X, np.zeros(20, dtype=np.int64))

    return {
        "g_empty": g_empty,
        "g_pure": g_pure,
        "g_bal": g_bal,
        "g_3": g_3,
        "feat": int(feat),
        "thr": float(thr),
        "gain": float(gain),
        "pure_split": [int(p_feat), float(p_thr), float(p_gain)],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
