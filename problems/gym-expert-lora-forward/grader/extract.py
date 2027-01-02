import json
import numpy as np
import solution


def _list(a):
    return np.asarray(a, dtype=np.float64).tolist()


def run_extract(seed: int = 921):
    rng = np.random.default_rng(seed)

    # 2D case
    x2 = rng.normal(size=(6, 10))
    W = rng.normal(size=(8, 10))
    A = rng.normal(scale=0.3, size=(3, 10))
    B = rng.normal(scale=0.3, size=(8, 3))
    alpha = 6.0

    W_orig = W.copy()
    x2_orig = x2.copy()
    A_orig = A.copy()
    B_orig = B.copy()

    y2 = solution.lora_forward(x2, W, A, B, alpha)
    gy2 = rng.normal(size=(6, 8))
    gA2, gB2 = solution.lora_backward(gy2, x2, A, B, alpha)
    Wm = solution.lora_merge(W, A, B, alpha)

    # 3D batch x seq case
    x3 = rng.normal(size=(2, 5, 10))
    y3 = solution.lora_forward(x3, W, A, B, alpha)
    gy3 = rng.normal(size=(2, 5, 8))
    gA3, gB3 = solution.lora_backward(gy3, x3, A, B, alpha)

    # Zero-initialized B check (LoRA init)
    B_zero = np.zeros_like(B)
    y_zero = solution.lora_forward(x2, W, A, B_zero, alpha)
    gA_zero, gB_zero = solution.lora_backward(gy2, x2, A, B_zero, alpha)

    # Rank-1 check
    A1 = rng.normal(scale=0.2, size=(1, 10))
    B1 = rng.normal(scale=0.2, size=(8, 1))
    y_r1 = solution.lora_forward(x2, W, A1, B1, 4.0)
    gA_r1, gB_r1 = solution.lora_backward(gy2, x2, A1, B1, 4.0)

    # Invalid shape / rank=0 checks
    bad_raised = True
    try:
        solution.lora_forward(x2, W, np.zeros((0, 10)), np.zeros((8, 0)), 1.0)
        bad_raised = False
    except ValueError:
        pass
    try:
        solution.lora_merge(W, A[:, :-1], B, alpha)
        bad_raised = False
    except ValueError:
        pass
    try:
        solution.lora_backward(gy2[:, :-1], x2, A, B, alpha)
        bad_raised = False
    except ValueError:
        pass

    unchanged = (
        np.array_equal(W, W_orig)
        and np.array_equal(x2, x2_orig)
        and np.array_equal(A, A_orig)
        and np.array_equal(B, B_orig)
    )

    return {
        "y2": _list(y2),
        "gA2": _list(gA2),
        "gB2": _list(gB2),
        "Wm": _list(Wm),
        "y3": _list(y3),
        "gA3": _list(gA3),
        "gB3": _list(gB3),
        "y_zero": _list(y_zero),
        "gA_zero": _list(gA_zero),
        "gB_zero": _list(gB_zero),
        "y_r1": _list(y_r1),
        "gA_r1": _list(gA_r1),
        "gB_r1": _list(gB_r1),
        "unchanged": bool(unchanged),
        "bad_raised": bool(bad_raised),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
