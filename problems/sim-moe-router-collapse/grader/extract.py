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

    # 4. Phase-2 Constraint Shift: 64-token skewed traffic spike under tight capacity.
    x_burst = np.abs(rng.normal(size=(64, 8))) + 0.5
    burst_layer = MoELayer(dim=8, hidden_dim=16, n_experts=4, top_k=2, seed=seed + 7)
    burst_layer.gate = np.zeros((8, 4), dtype=np.float64)
    burst_layer.gate[:, 0] = 8.0
    burst_layer.gate[:, 1] = 7.0
    res_burst = burst_layer.forward(x_burst, capacity_factor=0.5)
    # capacity = ceil(0.5 * 64 * 2 / 4) = 16 -> tokens 0..15 fill experts 0 & 1, 16..63 drop.
    burst_dropped = int(res_burst["dropped_count"])
    burst_residual_ok = bool(np.allclose(res_burst["output"][16:], x_burst[16:], atol=1e-10))
    burst_active_changed = bool(not np.allclose(res_burst["output"][:16], x_burst[:16], atol=1e-6))
    burst_finite = bool(np.all(np.isfinite(res_burst["output"])))
    burst_weights_ok = bool(np.allclose(res_burst["weights"].sum(axis=-1), 1.0, atol=1e-10))

    p_skew = np.tile(np.array([[0.91, 0.03, 0.03, 0.03]]), (64, 1))
    idx_skew = np.zeros((64, 1), dtype=np.int64)
    p_bal = np.full((64, 4), 0.25)
    idx_bal = np.tile(np.arange(4, dtype=np.int64), 16).reshape(64, 1)
    burst_loss_skew = total_loss(1.5, p_skew, idx_skew, 4, aux_weight=0.1)
    burst_loss_bal = total_loss(1.5, p_bal, idx_bal, 4, aux_weight=0.1)
    burst_aux_gap = float(burst_loss_skew - burst_loss_bal)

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
        "burst_dropped": burst_dropped,
        "burst_residual_ok": burst_residual_ok,
        "burst_active_changed": burst_active_changed,
        "burst_finite": burst_finite,
        "burst_weights_ok": burst_weights_ok,
        "burst_aux_gap": burst_aux_gap,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
