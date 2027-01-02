"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from calibrator import calibrate_and_evaluate


def run_diagnosis():
    # Smoke test at T=1.0 with interior probabilities misses all three bugs.
    logits = np.array([-0.5, 0.5])
    labels = np.array([0.0, 1.0])
    out = calibrate_and_evaluate(logits, labels, temperature=1.0, n_bins=5)
    assert len(out["probs"]) == 2
    assert 0.0 <= out["ece"] <= 1.0


if __name__ == "__main__":
    run_diagnosis()
