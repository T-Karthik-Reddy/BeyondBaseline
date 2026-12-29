import json
import numpy as np
import solution


def run_extract(seed: int = 405):
    opt = solution.Adam(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
    p = np.array([2.0, -3.0, 0.5], dtype=np.float64)
    p_orig = p.copy()
    g1 = np.array([0.4, -1.2, 0.0], dtype=np.float64)
    g2 = np.array([0.2, -0.5, 0.8], dtype=np.float64)
    p1 = opt.step(p, g1)
    not_mutated = bool(np.array_equal(p, p_orig))
    p2 = opt.step(p1, g2)

    # Optimize quadratic f(x) = sum((x - target)^2)
    target = np.array([1.5, -2.0, 3.0], dtype=np.float64)
    opt2 = solution.Adam(lr=0.15)
    x = np.zeros(3, dtype=np.float64)
    for _ in range(150):
        x = opt2.step(x, 2.0 * (x - target))

    return {
        "p1": np.asarray(p1, dtype=np.float64).tolist(),
        "p2": np.asarray(p2, dtype=np.float64).tolist(),
        "not_mutated": not_mutated,
        "final_x": np.asarray(x, dtype=np.float64).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
