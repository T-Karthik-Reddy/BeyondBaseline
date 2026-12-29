import json
import numpy as np
import solution


def run_extract(seed: int = 404):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(6, 3))
    y = rng.normal(0.0, 1.0, size=(6, 2))
    W1 = rng.normal(0.0, 0.5, size=(3, 4))
    b1 = rng.normal(0.0, 0.2, size=(4,))
    W2 = rng.normal(0.0, 0.5, size=(4, 2))
    b2 = rng.normal(0.0, 0.2, size=(2,))

    y_hat, cache = solution.forward(X, W1, b1, W2, b2)
    loss0 = float(solution.mse_loss(y_hat, y))
    grads = solution.backward(y, y_hat, cache)

    # Central finite differences for every parameter
    eps = 1e-6

    def num_grad(param, idx_set_fn):
        g = np.zeros_like(param)
        it = np.ndindex(param.shape)
        for idx in it:
            orig = param[idx]
            param[idx] = orig + eps
            lp = float(solution.mse_loss(idx_set_fn(), y))
            param[idx] = orig - eps
            lm = float(solution.mse_loss(idx_set_fn(), y))
            param[idx] = orig
            g[idx] = (lp - lm) / (2.0 * eps)
        return g

    def fwd():
        yh, _ = solution.forward(X, W1, b1, W2, b2)
        return yh

    ng_W1 = num_grad(W1, fwd)
    ng_b1 = num_grad(b1, fwd)
    ng_W2 = num_grad(W2, fwd)
    ng_b2 = num_grad(b2, fwd)

    # Overfit sanity check (30 steps)
    pW1, pb1, pW2, pb2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()
    for _ in range(40):
        yh, c = solution.forward(X, pW1, pb1, pW2, pb2)
        gr = solution.backward(y, yh, c)
        pW1 -= 0.3 * gr["dW1"]
        pb1 -= 0.3 * gr["db1"]
        pW2 -= 0.3 * gr["dW2"]
        pb2 -= 0.3 * gr["db2"]
    yh_end, _ = solution.forward(X, pW1, pb1, pW2, pb2)
    loss_end = float(solution.mse_loss(yh_end, y))

    return {
        "loss0": loss0,
        "loss_end": loss_end,
        "y_hat": np.asarray(y_hat, dtype=np.float64).tolist(),
        "grads": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in grads.items()},
        "num_grads": {
            "dW1": ng_W1.tolist(),
            "db1": ng_b1.tolist(),
            "dW2": ng_W2.tolist(),
            "db2": ng_b2.tolist(),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
