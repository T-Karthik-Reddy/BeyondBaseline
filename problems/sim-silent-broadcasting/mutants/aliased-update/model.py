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
    # MUTANT (aliased-update): skip and h alias x, and in-place clamp corrupts both!
    skip = x
    h = x
    h[h < 0.0] = 0.0
    h = layers.layer_norm(h, gamma, beta)
    a1 = np.maximum(0.0, h @ w1 + b1)
    delta = a1 @ w2 + b2
    return skip + delta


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
