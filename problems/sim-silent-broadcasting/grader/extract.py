import json
import numpy as np

import layers
import losses
import model


def run_extract(seed: int = 202):
    rng = np.random.default_rng(seed)

    # 1. Broadcasting test: (N,) preds vs (N, 1) targets
    preds = np.array([1.0, 2.5, -1.0, 4.0, 0.5], dtype=np.float64)
    targets = np.array([[1.2], [2.0], [-1.0], [3.5], [1.0]], dtype=np.float64)
    loss_mm, grad_mm = losses.mse_loss_and_grad(preds, targets)

    # 2. LayerNorm axis & batch independence test
    x_ln = rng.normal(2.0, 3.0, size=(4, 6))
    x_ln[1] = 10.0  # constant row to break axis=0 vs axis=-1 symmetry
    gamma = np.ones((6,), dtype=np.float64)
    beta = np.zeros((6,), dtype=np.float64)
    ln_out = layers.layer_norm(x_ln, gamma, beta)
    x_ln_b = x_ln.copy()
    x_ln_b[2] += 100.0
    ln_out_b = layers.layer_norm(x_ln_b, gamma, beta)
    ln_row0_shift = float(np.max(np.abs(ln_out[0] - ln_out_b[0])))
    ln_row_means = ln_out.mean(axis=-1).tolist()
    ln_row0_var = float(ln_out[0].var())

    # 3. Residual aliasing / immutability test
    x_res = np.array([[-2.0, 1.5, -0.5, 3.0], [0.5, -1.5, 2.0, -3.0]], dtype=np.float64)
    x_orig = x_res.copy()
    zeros_w = np.zeros((4, 4), dtype=np.float64)
    zeros_b = np.zeros((4,), dtype=np.float64)
    res_zero = model.residual_block(x_res, zeros_w, zeros_b, zeros_w, zeros_b, np.ones(4), np.zeros(4))
    input_mutated = bool(not np.allclose(x_res, x_orig, atol=1e-12))
    skip_err = float(np.max(np.abs(res_zero - x_orig)))

    # 4. End-to-end forward_loss check
    x_e2e = rng.normal(0.0, 1.5, size=(6, 4))
    params = {
        "w1": rng.normal(0.0, 0.3, size=(4, 4)),
        "b1": rng.normal(0.0, 0.1, size=(4,)),
        "w2": rng.normal(0.0, 0.3, size=(4, 4)),
        "b2": rng.normal(0.0, 0.1, size=(4,)),
        "gamma": np.ones((4,), dtype=np.float64),
        "beta": np.zeros((4,), dtype=np.float64),
    }
    head_w = rng.normal(0.0, 0.5, size=(4, 1))
    y_e2e = rng.normal(0.0, 1.0, size=(6,))
    e2e_loss, e2e_grad, e2e_out = model.forward_loss(x_e2e, y_e2e, head_w, params)

    return {
        "loss_mm": float(loss_mm),
        "grad_mm_shape": list(grad_mm.shape),
        "ln_row_means": ln_row_means,
        "ln_row0_var": ln_row0_var,
        "ln_row0_shift": ln_row0_shift,
        "input_mutated": input_mutated,
        "skip_err": skip_err,
        "e2e_loss": float(e2e_loss),
        "e2e_grad_shape": list(e2e_grad.shape),
        "e2e_out": e2e_out.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
