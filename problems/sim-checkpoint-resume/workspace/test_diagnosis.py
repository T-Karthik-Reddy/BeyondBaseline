"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from checkpoint import restore_checkpoint, save_checkpoint
from task import make_task
from trainer import Trainer


def run_diagnosis():
    X, y = make_task()
    first = Trainer(X, y).train(20)
    resumed = restore_checkpoint(Trainer(X, y), save_checkpoint(first))

    # The weights look right just after loading, so this misses all four bugs.
    assert np.array_equal(resumed.weights, first.weights)
    assert resumed.step == 20


if __name__ == "__main__":
    run_diagnosis()
