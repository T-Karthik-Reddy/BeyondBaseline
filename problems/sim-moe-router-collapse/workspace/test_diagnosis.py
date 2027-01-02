"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from moe_layer import MoELayer


def run_diagnosis():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 8))
    layer = MoELayer(dim=8, hidden_dim=16, n_experts=4, top_k=4, seed=0)
    out = layer.forward(x, capacity_factor=10.0)

    assert out["output"].shape == x.shape
    assert np.all(np.isfinite(out["output"]))
    assert out["dropped_count"] == 0


if __name__ == "__main__":
    run_diagnosis()
