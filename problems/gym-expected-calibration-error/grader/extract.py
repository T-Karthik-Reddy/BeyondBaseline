import json
import numpy as np
import solution


def run_extract(seed: int = 508):
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 0], dtype=np.float64)
    p = np.array([0.1, 0.2, 0.9, 0.85, 0.55, 0.95, 0.7, 0.3, 1.0, 0.05], dtype=np.float64)
    return solution.calibration_metrics(y, p, n_bins=5)


if __name__ == "__main__":
    print(json.dumps(run_extract()))
