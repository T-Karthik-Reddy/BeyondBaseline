"""Diagnosis tests proving each of the three RNG and splitting bugs."""
import numpy as np

from trainer import run_pipeline


def run_diagnosis():
    out = run_pipeline(n_samples=20, val_frac=0.25, batch_size=4, num_batches=4, seed=907)

    # 1. Consecutive batches must advance the RNG stream rather than repeating batch 0.
    batches = out["batches"]
    assert len({tuple(b) for b in batches}) > 1, f"all batches are identical: {batches}"

    # 2. Resumed RNG sequence must match an uninterrupted run exactly.
    assert np.allclose(out["continuous"], out["resumed"], atol=1e-12), (
        f"resumed run diverged from continuous run: {out['continuous']} vs {out['resumed']}"
    )

    # 3. Train and validation splits must be strictly disjoint and cover all samples.
    train_set = set(out["train_idx"])
    val_set = set(out["val_idx"])
    assert train_set.isdisjoint(val_set), f"train and val overlap: {train_set & val_set}"
    assert len(train_set) + len(val_set) == 20, "splits do not partition all 20 samples"


if __name__ == "__main__":
    run_diagnosis()
