"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from threshold import run_threshold_pipeline


def run_diagnosis():
    # Smoke test with identical train/val, equal priors, and positive predictions misses all three bugs.
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    out = run_threshold_pipeline(
        train_scores=scores,
        train_labels=labels,
        val_scores=scores,
        val_labels=labels,
        candidates=[0.5],
        train_prior=0.5,
        deploy_prior=0.5,
    )
    assert abs(out["base_threshold"] - 0.5) < 1e-6
    assert abs(out["deploy_threshold"] - 0.5) < 1e-6
    assert abs(out["val_metrics"]["f1"] - 1.0) < 1e-6


if __name__ == "__main__":
    run_diagnosis()
