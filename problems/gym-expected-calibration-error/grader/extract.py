import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.7, 0.9, size=400)
    # Overconfident at both ends, so the gaps have different signs and the number of bins matters.
    y = (rng.random(400) < 0.3 + 0.4 * p).astype(np.float64)
    return y, p


def run_extract(seed: int = 508):
    y, p = _data(seed)
    runs = {f"bins_{n}": solution.calibration_metrics(y, p, n_bins=n) for n in (1, 5, 15)}
    runs["edges"] = solution.calibration_metrics(np.array([1.0, 0.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0, 0.0]), n_bins=5)
    runs["perfect"] = solution.calibration_metrics(np.array([1.0, 0.0, 1.0]), np.array([1.0, 0.0, 1.0]), n_bins=5)
    return {name: {k: float(m[k]) for k in ("brier", "ece")} for name, m in runs.items()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
