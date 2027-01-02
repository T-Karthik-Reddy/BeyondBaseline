import numpy as np


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict:
    """Compute validation predictions and MSE loss."""
    # BUG: never switches model into eval mode before running forward passes.
    preds = model.forward(x)
    loss = float(np.mean((preds - y) ** 2))
    return {"loss": loss, "preds": preds, "model_training_during_eval": model.training}
