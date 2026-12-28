import json
import numpy as np
import solution


def run_extract(seed: int = 202):
    rng = np.random.default_rng(seed)
    z_ext = np.array([-1000.0, -50.0, -2.0, 0.0, 2.0, 50.0, 1000.0], dtype=np.float64)
    y_ext = np.array([0, 0, 0, 1, 1, 1, 0], dtype=np.float64)
    w_reg = np.array([1.5, -2.0, 0.5], dtype=np.float64)

    n = 240
    X0 = rng.normal(-1.2, 0.9, size=(n // 2, 3))
    X1 = rng.normal(1.2, 0.9, size=(n // 2, 3))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])

    w, b = solution.fit_logistic(X, y, lr=0.15, steps=500, l2=0.5)
    preds = (solution.sigmoid(X @ w + b) >= 0.5).astype(np.float64)
    w_noreg, b_noreg = solution.fit_logistic(X, y, lr=0.15, steps=500, l2=0.0)

    return {
        "sig_ext": np.asarray(solution.sigmoid(z_ext), dtype=np.float64).tolist(),
        "bce_ext": float(solution.bce_loss(z_ext, y_ext)),
        "bce_l2": float(solution.bce_loss(z_ext, y_ext, w=w_reg, l2=2.0)),
        "acc": float(np.mean(preds == y)),
        "w_norm_reg": float(np.linalg.norm(w)),
        "w_norm_noreg": float(np.linalg.norm(w_noreg)),
        "b_reg": float(b),
        "b_noreg": float(b_noreg),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
