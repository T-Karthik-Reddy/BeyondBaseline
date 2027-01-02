import json
import numpy as np

from calibrator import calibrate_and_evaluate
from ece import expected_calibration_error


def run_extract(seed: int = 909):
    t = 2.0 + float(seed % 3)
    logits = np.array([-2.0, 0.0, 2.0, 4.0])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    scaled = calibrate_and_evaluate(logits, labels, temperature=t, n_bins=10)

    rejected = {}
    for bad in (0.0, -2.0, float("nan")):
        key = str(bad)
        try:
            calibrate_and_evaluate(logits, labels, temperature=bad, n_bins=10)
            rejected[key] = False
        except ValueError:
            rejected[key] = True

    top_bin_ece = expected_calibration_error(np.array([1.0, 1.0]), np.array([0.0, 0.0]), n_bins=10)
    mixed_ece = expected_calibration_error(np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 0.0]), n_bins=10)
    return {
        "t": t,
        "probs": scaled["probs"],
        "rejected": rejected,
        "top_bin_ece": float(top_bin_ece),
        "mixed_ece": float(mixed_ece),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
