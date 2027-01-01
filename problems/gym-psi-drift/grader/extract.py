import json
import numpy as np
import solution


def run_extract(seed: int = 506):
    rng = np.random.default_rng(seed)
    exp = rng.normal(0.0, 1.0, size=1000)
    clean = rng.normal(0.0, 1.0, size=1000)
    drifted = rng.normal(1.2, 1.0, size=1000)
    return {
        "psi_same": float(solution.compute_psi(exp, exp)),
        "psi_clean": float(solution.compute_psi(exp, clean)),
        "psi_drift": float(solution.compute_psi(exp, drifted)),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
