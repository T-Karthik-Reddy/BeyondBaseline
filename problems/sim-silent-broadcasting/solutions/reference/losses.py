import numpy as np


def mse_loss_and_grad(preds: np.ndarray, targets: np.ndarray):
    preds_arr = np.asarray(preds, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.float64)

    p_flat = preds_arr.reshape(-1)
    t_flat = targets_arr.reshape(-1)
    if p_flat.shape != t_flat.shape:
        raise ValueError(f"Shape mismatch: preds {preds_arr.shape} vs targets {targets_arr.shape}")

    diff = p_flat - t_flat
    loss = float(np.mean(diff ** 2))
    grad = ((2.0 * diff) / diff.size).reshape(preds_arr.shape)
    return loss, grad
