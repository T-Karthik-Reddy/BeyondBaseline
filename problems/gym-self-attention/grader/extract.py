import json
import numpy as np
import solution


def run_extract(seed: int = 501):
    rng = np.random.default_rng(seed)
    Q = rng.normal(0.0, 1.0, size=(2, 5, 8))
    K = rng.normal(0.0, 1.0, size=(2, 5, 8))
    V = rng.normal(0.0, 1.0, size=(2, 5, 6))

    out_full, w_full = solution.scaled_dot_product_attention(Q, K, V, causal=False)
    out_c, w_c = solution.scaled_dot_product_attention(Q, K, V, causal=True)

    # Perturb future tokens (positions 3, 4) and check position 0, 1, 2 stay identical
    K_pert, V_pert = K.copy(), V.copy()
    K_pert[:, 3:, :] += 50.0
    V_pert[:, 3:, :] -= 50.0
    out_c_pert, _ = solution.scaled_dot_product_attention(Q, K_pert, V_pert, causal=True)

    # Custom padding mask (last key masked out for all queries)
    pad_mask = np.ones((2, 5, 5), dtype=bool)
    pad_mask[:, :, -1] = False
    _, w_pad = solution.scaled_dot_product_attention(Q, K, V, causal=False, mask=pad_mask)

    return {
        "out_full": np.asarray(out_full).tolist(),
        "w_full": np.asarray(w_full).tolist(),
        "out_c": np.asarray(out_c).tolist(),
        "w_c": np.asarray(w_c).tolist(),
        "future_diff": float(np.max(np.abs(out_c[:, :3, :] - out_c_pert[:, :3, :]))),
        "pad_last_col_max": float(np.max(np.abs(w_pad[:, :, -1]))),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
