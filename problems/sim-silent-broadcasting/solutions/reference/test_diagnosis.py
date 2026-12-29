import numpy as np

import layers
import losses
import model


def run_diagnosis():
    # 1. Catch silent (N,) vs (N, 1) broadcasting in loss
    preds = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    targets = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    loss, grad = losses.mse_loss_and_grad(preds, targets)
    assert loss < 1e-12, f"Silent broadcasting corrupted MSE loss: {loss}"
    assert grad.shape == preds.shape, f"Grad shape {grad.shape} != preds shape {preds.shape}"

    # 2. Catch batch-axis LayerNorm bug
    x_ln = np.array([[1.0, 3.0, 5.0, 7.0], [10.0, 10.0, 10.0, 10.0]], dtype=np.float64)
    gamma = np.ones((4,), dtype=np.float64)
    beta = np.zeros((4,), dtype=np.float64)
    ln_out = layers.layer_norm(x_ln, gamma, beta)
    assert np.allclose(ln_out.mean(axis=-1), 0.0, atol=1e-5), (
        f"LayerNorm must have zero mean along feature axis -1, got {ln_out.mean(axis=-1)}"
    )
    assert np.allclose(ln_out[0].var(), 1.0, atol=1e-3), (
        f"LayerNorm row 0 variance should be ~1.0, got {ln_out[0].var()}"
    )
    x_ln_b = x_ln.copy()
    x_ln_b[1] += 50.0
    ln_out_b = layers.layer_norm(x_ln_b, gamma, beta)
    assert np.allclose(ln_out[0], ln_out_b[0], atol=1e-9), "LayerNorm leaked across batch rows"

    # 3. Catch in-place aliased skip corruption
    x_res = np.array([[-2.0, 1.0, -0.5, 3.0], [0.5, -1.5, 2.0, -3.0]], dtype=np.float64)
    x_orig = x_res.copy()
    zeros_w = np.zeros((4, 4), dtype=np.float64)
    zeros_b = np.zeros((4,), dtype=np.float64)
    res_out = model.residual_block(x_res, zeros_w, zeros_b, zeros_w, zeros_b, gamma, beta)
    assert np.allclose(x_res, x_orig, atol=1e-12), "residual_block mutated caller input in place"
    assert np.allclose(res_out, x_orig, atol=1e-12), "Skip connection was corrupted by aliasing"
