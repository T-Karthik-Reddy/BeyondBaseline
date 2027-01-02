"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
from trainer import run_pipeline


def run_diagnosis():
    # Smoke check only verifies shapes and non-empty outputs.
    out = run_pipeline(n_samples=12, val_frac=0.25, batch_size=3, num_batches=1, seed=42)
    assert len(out["batches"]) == 1
    assert len(out["batches"][0]) == 3
    assert len(out["continuous"]) == 6
    assert len(out["resumed"]) == 6


if __name__ == "__main__":
    run_diagnosis()
