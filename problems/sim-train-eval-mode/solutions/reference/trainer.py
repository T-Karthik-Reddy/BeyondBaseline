from contextlib import contextmanager

import numpy as np

from evaluator import evaluate


@contextmanager
def eval_mode(model):
    """Run a block with model in eval mode, then restore prior training flags."""
    prev_model = model.training
    prev_layers = [layer.training for layer in model.layers()]
    model.eval()
    try:
        yield model
    finally:
        model.training = prev_model
        for layer, flag in zip(model.layers(), prev_layers):
            layer.training = flag


def run_validation_cycle(model, x_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Run validation and restore the model to whatever mode it had before."""
    with eval_mode(model):
        metrics = evaluate(model, x_val, y_val)
    return metrics
