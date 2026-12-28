import json
import numpy as np
import solution


def run_extract(seed: int = 101):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(120, 4))
    w_true = np.array([2.5, -1.3, 0.7, 3.2], dtype=np.float64)
    b_true = -0.8
    y = X @ w_true + b_true + rng.normal(0.0, 0.05, size=(120,))

    w0 = np.array([0.4, -0.2, 0.1, 0.8], dtype=np.float64)
    b0 = 0.3
    loss0 = float(solution.mse_loss(X, y, w0, b0))
    dw, db = solution.compute_gradients(X, y, w0, b0)

    eps = 1e-6
    dw_num = np.zeros_like(w0)
    for j in range(len(w0)):
        wp = w0.copy()
        wm = w0.copy()
        wp[j] += eps
        wm[j] -= eps
        dw_num[j] = (float(solution.mse_loss(X, y, wp, b0)) - float(solution.mse_loss(X, y, wm, b0))) / (2.0 * eps)
    db_num = (float(solution.mse_loss(X, y, w0, b0 + eps)) - float(solution.mse_loss(X, y, w0, b0 - eps))) / (2.0 * eps)

    wf, bf, hist = solution.fit_linear_regression(X, y, lr=0.05, steps=600)
    final_loss = float(solution.mse_loss(X, y, wf, bf))

    return {
        "loss0": loss0,
        "dw": np.asarray(dw, dtype=np.float64).tolist(),
        "db": float(db),
        "dw_num": dw_num.tolist(),
        "db_num": float(db_num),
        "wf": np.asarray(wf, dtype=np.float64).tolist(),
        "bf": float(bf),
        "history": [float(v) for v in hist],
        "final_loss": final_loss,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
