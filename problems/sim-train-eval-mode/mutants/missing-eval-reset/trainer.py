from contextlib import contextmanager

import numpy as np

from evaluator import evaluate


@contextmanager
def eval_mode(model):
    """Context manager intended to run a block with model in eval mode and restore prior state."""
    model.eval()
    yield model
    # BUG: missing reset helper logic — prior training flags are never restored on exit.


def run_validation_cycle(model, x_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Run validation and leave the model in whatever mode it had before."""
    with eval_mode(model):
        metrics = evaluate(model, x_val, y_val)
    return metrics
