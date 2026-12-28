import json
import numpy as np
import solution


def _to_list(arr):
    return np.asarray(arr, dtype=np.float64).tolist()


def run_extract(seed: int = 42):
    rng = np.random.default_rng(seed)

    # 1D vector
    z_1d = np.array([1.2, -0.4, 2.7, 0.0], dtype=np.float64)
    # 2D normal batch
    z_batch = rng.normal(0, 2.0, size=(8, 5))
    y_batch = rng.integers(0, 5, size=(8,))
    # Extreme positive & negative logits
    z_extreme = np.array([
        [1000.0, 1001.0, 999.0, 500.0],
        [-1000.0, -999.5, -1002.0, -999.0],
        [1200.0, -1200.0, 0.0, 1199.0],
    ], dtype=np.float64)
    y_extreme = np.array([1, 2, 1], dtype=np.int64)

    # Shift invariance test
    shift = 345.67
    s_base = solution.softmax(z_batch)
    s_shift = solution.softmax(z_batch + shift)

    # Finite-difference check inputs (keep small for clean numerical diff)
    z_grad = rng.normal(0, 1.0, size=(4, 3))
    y_grad = np.array([0, 2, 1, 2], dtype=np.int64)
    eps = 1e-6
    num_grad = np.zeros_like(z_grad)
    for i in range(z_grad.shape[0]):
        for j in range(z_grad.shape[1]):
            zp = z_grad.copy()
            zm = z_grad.copy()
            zp[i, j] += eps
            zm[i, j] -= eps
            lp = float(solution.cross_entropy_loss(zp, y_grad))
            lm = float(solution.cross_entropy_loss(zm, y_grad))
            num_grad[i, j] = (lp - lm) / (2.0 * eps)

    return {
        "s_1d": _to_list(solution.softmax(z_1d)),
        "s_batch": _to_list(s_base),
        "s_shift": _to_list(s_shift),
        "s_extreme": _to_list(solution.softmax(z_extreme)),
        "loss_batch": float(solution.cross_entropy_loss(z_batch, y_batch)),
        "loss_extreme": float(solution.cross_entropy_loss(z_extreme, y_extreme)),
        "grad_analytical": _to_list(solution.cross_entropy_grad(z_grad, y_grad)),
        "grad_numeric": _to_list(num_grad),
        "grad_extreme": _to_list(solution.cross_entropy_grad(z_extreme, y_extreme)),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
