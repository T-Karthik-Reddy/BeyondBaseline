import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    expected = rng.gamma(2.0, 1.5, size=1000)
    return expected, rng.gamma(2.0, 1.5, size=800), rng.gamma(2.0, 1.5, size=700) * 1.6 - 1.0


def run_extract(seed: int = 506):
    expected, clean, drifted = _data(seed)
    return {
        "same": float(solution.compute_psi(expected, expected)),
        "clean": float(solution.compute_psi(expected, clean)),
        "drifted": float(solution.compute_psi(expected, drifted)),
        "bins_4": float(solution.compute_psi(expected, drifted, n_bins=4)),
        "outside": float(solution.compute_psi(expected, expected + 1000.0)),
        "outside_eps": float(solution.compute_psi(expected, expected - 1000.0, eps=1e-3)),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
