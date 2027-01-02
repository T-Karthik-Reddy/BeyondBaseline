import json

import numpy as np

from evaluator import evaluate
from layers import SimpleMLP
from trainer import eval_mode, run_validation_cycle


def run_extract(seed: int = 901):
    rng = np.random.default_rng(seed)
    x_train = rng.normal(loc=0.5, scale=1.5, size=(40, 6))
    x_val = rng.normal(loc=6.0, scale=4.0, size=(20, 6))
    y_val = rng.normal(size=(20, 3))

    model = SimpleMLP(6, 12, 3, dropout_rate=0.4, seed=seed)
    model.train()
    model.forward(x_train)
    warm_mean = model.bn1.running_mean.copy()
    warm_var = model.bn1.running_var.copy()

    # Check 1: evaluate() called while model is in train() mode.
    r1 = evaluate(model, x_val, y_val)
    r2 = evaluate(model, x_val, y_val)
    eval_deterministic = bool(np.allclose(r1["preds"], r2["preds"], atol=1e-10))
    eval_flag_ok = bool(r1.get("model_training_during_eval") is False)
    after_eval_restored = bool(model.training is True and all(l.training is True for l in model.layers()))

    # Check 2: running stats invariance under eval() forward on shifted distribution.
    model.eval()
    before_mean = model.bn1.running_mean.copy()
    before_var = model.bn1.running_var.copy()
    eval_ref_preds = model.forward(x_val)
    mean_diff = float(np.max(np.abs(model.bn1.running_mean - before_mean)))
    var_diff = float(np.max(np.abs(model.bn1.running_var - before_var)))
    matches_eval_ref = bool(np.allclose(r1["preds"], eval_ref_preds, atol=1e-10))

    # Check 3: eval_mode() restores prior training mode for both train and eval callers.
    model.train()
    inside_flag = None
    with eval_mode(model):
        inside_flag = bool(model.training)
    after_ctx_train = bool(model.training is True and all(l.training is True for l in model.layers()))

    model.eval()
    with eval_mode(model):
        inside_flag_eval = bool(model.training)
    after_ctx_eval = bool(model.training is False and all(l.training is False for l in model.layers()))

    model.train()
    run_validation_cycle(model, x_val, y_val)
    after_cycle_train = bool(model.training is True and all(l.training is True for l in model.layers()))

    # Check 4: forward in train mode still updates running stats.
    model.train()
    model.forward(x_train)
    train_updated_stats = bool(
        not np.allclose(model.bn1.running_mean, warm_mean)
        or not np.allclose(model.bn1.running_var, warm_var)
    )

    return {
        "eval_deterministic": eval_deterministic,
        "eval_flag_ok": eval_flag_ok,
        "after_eval_restored": after_eval_restored,
        "matches_eval_ref": matches_eval_ref,
        "mean_diff": mean_diff,
        "var_diff": var_diff,
        "inside_flag": inside_flag,
        "inside_flag_eval": inside_flag_eval,
        "after_ctx_train": after_ctx_train,
        "after_ctx_eval": after_ctx_eval,
        "after_cycle_train": after_cycle_train,
        "train_updated_stats": train_updated_stats,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
