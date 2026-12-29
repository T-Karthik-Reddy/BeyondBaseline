"""Write checks in run_diagnosis() that PASS on the clean repo and FAIL on each mutant."""
import numpy as np

from data_gen import build_dataset
from model import MLPClassifier
from scheduler import CosineDecayScheduler
from trainer import train_epoch_or_steps


def run_diagnosis():
    X, y = build_dataset(seed=808, n_samples=64)
    model = MLPClassifier(in_dim=X.shape[1], hidden_dim=16, num_classes=3, dropout_p=0.2, seed=808)
    sched = CosineDecayScheduler(base_lr=0.1, total_opt_steps=8, min_lr=0.01)
    res = train_epoch_or_steps(model, sched, X, y, micro_batch_size=16, accum_steps=2, epochs=2, seed=808)

    # Starter smoke check only verifies finite loss (will NOT catch the 3 mutants!)
    assert np.isfinite(res["final_loss"]), "Training loss is not finite"


if __name__ == "__main__":
    run_diagnosis()
