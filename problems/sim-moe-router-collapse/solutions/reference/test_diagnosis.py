import numpy as np

from dispatch import top_k_weights
from moe_layer import MoELayer
from router import compute_aux_loss, total_loss


def run_diagnosis():
    # 1. total_loss must include weighted load-balancing auxiliary loss.
    collapsed_probs = np.tile(np.array([[0.97, 0.01, 0.01, 0.01]]), (8, 1))
    collapsed_idx = np.zeros((8, 1), dtype=np.int64)
    aux = compute_aux_loss(collapsed_probs, collapsed_idx, n_experts=4)
    loss = total_loss(1.5, collapsed_probs, collapsed_idx, n_experts=4, aux_weight=0.1)
    assert np.isclose(loss, 1.5 + 0.1 * aux) and loss > 1.5, "total_loss ignored load-balance aux loss"

    # 2. top_k_weights must renormalize selected weights to sum to 1.0 per token.
    probs = np.array([[0.5, 0.3, 0.15, 0.05], [0.1, 0.4, 0.4, 0.1]])
    _, w = top_k_weights(probs, k=2)
    assert np.allclose(w.sum(axis=-1), 1.0), f"top-k weights do not sum to 1: {w.sum(axis=-1)}"

    # 3. Dropped tokens must be preserved via the residual connection (output == x).
    rng = np.random.default_rng(3)
    x = np.abs(rng.normal(size=(12, 8))) + 0.5
    layer = MoELayer(dim=8, hidden_dim=16, n_experts=4, top_k=1, seed=3)
    # Force every token to route to expert 0 so capacity overflows heavily.
    layer.gate = np.zeros((8, 4), dtype=np.float64)
    layer.gate[:, 0] = 5.0
    out = layer.forward(x, capacity_factor=0.5)
    assert out["dropped_count"] > 0, "test setup did not trigger capacity drops"
    assert np.allclose(out["output"][-1], x[-1]), "dropped token was zeroed instead of preserved via residual"


if __name__ == "__main__":
    run_diagnosis()
