"""Write diagnostic checks in run_diagnosis() that PASS on the clean codebase and FAIL on every mutant."""
import numpy as np

import losses
import model


def run_diagnosis():
    # Naive smoke test: uniform positive inputs and matching (4, 1) shapes (misses all 3 bugs!)
    x = np.ones((4, 6), dtype=np.float64)
    params = {
        "w1": np.zeros((6, 6), dtype=np.float64),
        "b1": np.zeros((6,), dtype=np.float64),
        "w2": np.zeros((6, 6), dtype=np.float64),
        "b2": np.zeros((6,), dtype=np.float64),
        "gamma": np.ones((6,), dtype=np.float64),
        "beta": np.zeros((6,), dtype=np.float64),
    }
    head_w = np.ones((6, 1), dtype=np.float64)
    targets = np.ones((4, 1), dtype=np.float64) * 6.0
    loss, grad, out = model.forward_loss(x, targets, head_w, params)
    assert np.isfinite(loss) and out.shape == (4, 6)
    _ = (losses, grad)
