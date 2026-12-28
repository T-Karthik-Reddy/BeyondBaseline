import json
import numpy as np
import solution


def run_extract(seed: int = 303):
    rng = np.random.default_rng(seed)
    x2 = rng.normal(3.0, 5.0, size=(4, 8))
    x3 = rng.normal(-2.0, 1.5, size=(2, 5, 6))
    g2 = rng.uniform(0.5, 2.0, size=(8,))
    b2 = rng.normal(0.0, 1.0, size=(8,))
    g3 = np.ones((6,), dtype=np.float64)
    b3 = np.zeros((6,), dtype=np.float64)
    x_const = np.full((3, 6), 42.0, dtype=np.float64)

    y2 = solution.layer_norm(x2, g2, b2, eps=1e-5)
    y3 = solution.layer_norm(x3, g3, b3, eps=1e-5)
    y3_shifted = solution.layer_norm(x3 + rng.normal(100.0, 10.0, size=(2, 5, 1)), g3, b3, eps=1e-5)
    y_const = solution.layer_norm(x_const, np.full(6, 2.0), np.full(6, -1.0), eps=1e-5)

    return {
        "y2": np.asarray(y2, dtype=np.float64).tolist(),
        "y3": np.asarray(y3, dtype=np.float64).tolist(),
        "y3_shifted": np.asarray(y3_shifted, dtype=np.float64).tolist(),
        "y_const": np.asarray(y_const, dtype=np.float64).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
