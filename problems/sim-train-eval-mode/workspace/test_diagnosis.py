"""Write checks in run_diagnosis() that PASS on the fixed repo and FAIL on each single-bug version."""
import numpy as np

from evaluator import evaluate
from layers import SimpleMLP


def run_diagnosis():
    rng = np.random.default_rng(0)
    x_val = rng.normal(size=(8, 4))
    y_val = rng.normal(size=(8, 2))
    model = SimpleMLP(4, 8, 2, dropout_rate=0.0, seed=0)
    model.eval()

    result = evaluate(model, x_val, y_val)
    assert np.isfinite(result["loss"])
    assert result["preds"].shape == (8, 2)


if __name__ == "__main__":
    run_diagnosis()
