import numpy as np

from checkpoint import restore_checkpoint, save_checkpoint
from task import make_task
from trainer import Trainer


def run_diagnosis():
    X, y = make_task()
    full = Trainer(X, y).train(60)

    # 50 rows in batches of 8 give 6 steps per epoch, so step 20 is in the middle of one.
    first = Trainer(X, y).train(20)
    saved = save_checkpoint(first)
    first.train(5)  # must not change the checkpoint
    resumed = restore_checkpoint(Trainer(X, y), saved).train(40)

    for a, b in zip(full.history[20:], resumed.history):
        assert a["lr"] == b["lr"], f"the learning rate differs at step {a['step']}"
        assert a["rows"] == b["rows"], f"the batch differs at step {a['step']}"
    assert np.allclose(full.weights, resumed.weights, rtol=0, atol=1e-12), "the resumed run ended with other weights"


if __name__ == "__main__":
    run_diagnosis()
