import numpy as np

import layers
import losses


def residual_block(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    x_safe = np.array(x, dtype=np.float64, copy=True)
    normed = layers.layer_norm(x_safe, gamma, beta)
    hidden = np.where(normed @ w1 + b1 > 0.0, normed @ w1 + b1, 0.0)
    return x_safe + hidden @ w2 + b2


def forward_loss(x: np.ndarray, targets: np.ndarray, head_w: np.ndarray, params: dict):
    out = residual_block(
        x,
        params["w1"],
        params["b1"],
        params["w2"],
        params["b2"],
        params["gamma"],
        params["beta"],
    )
    preds = out @ head_w
    loss, grad_preds = losses.mse_loss_and_grad(preds, targets)
    return loss, grad_preds, out
