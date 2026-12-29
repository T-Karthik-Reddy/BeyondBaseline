import numpy as np


def mse_loss_and_grad(preds: np.ndarray, targets: np.ndarray):
    p = np.asarray(preds, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    p_squeezed = np.squeeze(p) if p.ndim == 2 and p.shape[1] == 1 else p
    t_squeezed = np.squeeze(t) if t.ndim == 2 and t.shape[1] == 1 else t
    if p_squeezed.shape != t_squeezed.shape:
        raise ValueError(f"Incompatible shapes: {p.shape} vs {t.shape}")
    err = p_squeezed - t_squeezed
    loss = float(np.dot(err, err) / err.size)
    grad = (2.0 * err / err.size).reshape(p.shape)
    return loss, grad
