import numpy as np

from evaluator import evaluate
from layers import SimpleMLP
from trainer import eval_mode, run_validation_cycle


def run_diagnosis():
    rng = np.random.default_rng(7)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(32, 4))
    x_val = rng.normal(loc=5.0, scale=3.0, size=(16, 4))
    y_val = rng.normal(size=(16, 2))

    # Warm up running stats in training mode.
    model = SimpleMLP(4, 8, 2, dropout_rate=0.4, seed=11)
    model.train()
    model.forward(x_train)

    # 1. evaluate() must switch into eval mode (deterministic, no dropout noise).
    r1 = evaluate(model, x_val, y_val)
    r2 = evaluate(model, x_val, y_val)
    assert r1["model_training_during_eval"] is False, "evaluate() left model in training mode"
    assert np.allclose(r1["preds"], r2["preds"]), "evaluate() was non-deterministic (dropout active?)"

    # 2. BatchNorm running stats must NOT mutate during eval.
    model.eval()
    before_mean = model.bn1.running_mean.copy()
    before_var = model.bn1.running_var.copy()
    model.forward(x_val)
    assert np.allclose(model.bn1.running_mean, before_mean), "running_mean mutated during eval"
    assert np.allclose(model.bn1.running_var, before_var), "running_var mutated during eval"

    # 3. eval_mode() context helper must restore prior training flags on exit.
    model.train()
    with eval_mode(model):
        assert model.training is False, "eval_mode() did not disable model.training"
    assert model.training is True, "eval_mode() did not restore model.training"
    assert all(layer.training is True for layer in model.layers()), "eval_mode() did not restore layer flags"

    run_validation_cycle(model, x_val, y_val)
    assert model.training is True, "run_validation_cycle() did not restore model.training"


if __name__ == "__main__":
    run_diagnosis()
