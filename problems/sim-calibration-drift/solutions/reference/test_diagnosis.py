"""Diagnosis tests proving each of the three calibration bugs."""
import numpy as np

from calibrator import calibrate_and_evaluate
from ece import expected_calibration_error


def run_diagnosis():
    # 1. Higher temperature must soften logits (divide by T, not multiply by T).
    out = calibrate_and_evaluate(np.array([2.0]), np.array([1.0]), temperature=2.0, n_bins=5)
    expected_p = 1.0 / (1.0 + np.exp(-1.0))
    assert abs(out["probs"][0] - expected_p) < 1e-6, (
        f"expected softened prob {expected_p:.6f}, got {out['probs'][0]:.6f}"
    )

    # 2. Zero and negative temperatures must raise ValueError.
    for bad_t in (0.0, -1.5):
        raised = False
        try:
            calibrate_and_evaluate(np.array([1.0]), np.array([1.0]), temperature=bad_t)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for temperature={bad_t}"

    # 3. ECE must include predictions where p == 1.0 in the top bin.
    ece_val = expected_calibration_error(np.array([1.0]), np.array([0.0]), n_bins=10)
    assert abs(ece_val - 1.0) < 1e-6, f"expected ECE=1.0 for p=1.0 wrong prediction, got {ece_val}"


if __name__ == "__main__":
    run_diagnosis()
