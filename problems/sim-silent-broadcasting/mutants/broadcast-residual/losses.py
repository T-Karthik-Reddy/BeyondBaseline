import numpy as np


def mse_loss_and_grad(preds: np.ndarray, targets: np.ndarray):
    preds_arr = np.asarray(preds, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)
    # MUTANT (broadcast-residual): (N,) - (N, 1) silently broadcasts to (N, N)!
    diff = preds_arr - targets_arr
    loss = float(np.mean(diff ** 2))
    grad = (2.0 * diff) / diff.size
    return loss, grad
