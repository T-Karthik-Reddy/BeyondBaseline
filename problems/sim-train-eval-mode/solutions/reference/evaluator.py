import numpy as np


def evaluate(model, x: np.ndarray, y: np.ndarray) -> dict:
    """Compute validation predictions and MSE loss deterministically in eval mode."""
    prev_model = model.training
    prev_layers = [layer.training for layer in model.layers()]
    model.eval()
    try:
        preds = model.forward(x)
        loss = float(np.mean((preds - y) ** 2))
        return {"loss": loss, "preds": preds, "model_training_during_eval": model.training}
    finally:
        model.training = prev_model
        for layer, flag in zip(model.layers(), prev_layers):
            layer.training = flag
