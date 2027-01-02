import json

import numpy as np

from dispatch import top_k_weights
from moe_layer import MoELayer
from router import compute_aux_loss, total_loss


def run_extract(seed: int = 903):
    rng = np.random.default_rng(seed)

    # 1. Load-balancing aux loss included in total_loss.
    p_collapsed = np.tile(np.array([[0.94, 0.02, 0.02, 0.02]]), (16, 1))
    idx_collapsed = np.zeros((16, 1), dtype=np.int64)
    p_uniform = np.full((16, 4), 0.25)
    idx_uniform = np.tile(np.arange(4, dtype=np.int64), 4).reshape(16, 1)

    aux_c = compute_aux_loss(p_collapsed, idx_collapsed, 4)
    aux_u = compute_aux_loss(p_uniform, idx_uniform, 4)
    loss_c = total_loss(2.0, p_collapsed, idx_collapsed, 4, aux_weight=0.05)
    loss_u = total_loss(2.0, p_uniform, idx_uniform, 4, aux_weight=0.05)
    aux_matches = bool(np.isclose(loss_c, 2.0 + 0.05 * aux_c, atol=1e-10) and np.isclose(loss_u, 2.0 + 0.05 * aux_u, atol=1e-10))
    aux_penalizes_collapse = bool(loss_c > loss_u + 0.1)

    # 2. Top-k renormalization.
    probs = rng.dirichlet(np.ones(6), size=10)
    idx, weights = top_k_weights(probs, k=2)
    topk_sums = weights.sum(axis=-1)
    topk_normalized = bool(np.allclose(topk_sums, 1.0, atol=1e-10))
    topk_shape_ok = bool(idx.shape == (10, 2) and weights.shape == (10, 2))
    topk_monotone = bool(np.all(weights[:, 0] >= weights[:, 1] - 1e-12))

    # 3. Dropped token residual preservation.
    x = np.abs(rng.normal(size=(16, 8))) + 0.5
    layer = MoELayer(dim=8, hidden_dim=16, n_experts=4, top_k=1, seed=seed)
    layer.gate = np.zeros((8, 4), dtype=np.float64)
    layer.gate[:, 0] = 6.0  # force overload on expert 0 for every token
    res = layer.forward(x, capacity_factor=0.5)
    dropped = int(res["dropped_count"])
    # Capacity = ceil(0.5 * 16 * 1 / 4) = 2, so tokens 2..15 are guaranteed dropped.
    residual_preserved = bool(np.allclose(res["output"][2:], x[2:], atol=1e-10))
    active_changed = bool(not np.allclose(res["output"][:2], x[:2], atol=1e-6))

    return {
        "aux_matches": aux_matches,
        "aux_penalizes_collapse": aux_penalizes_collapse,
        "loss_collapsed": float(loss_c),
        "loss_uniform": float(loss_u),
        "topk_normalized": topk_normalized,
        "topk_shape_ok": topk_shape_ok,
        "topk_monotone": topk_monotone,
        "max_topk_sum_err": float(np.max(np.abs(topk_sums - 1.0))),
        "dropped_count": dropped,
        "residual_preserved": residual_preserved,
        "active_changed": active_changed,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
