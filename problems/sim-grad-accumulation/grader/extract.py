import json
import numpy as np

from data_gen import build_dataset
from model import MLPClassifier
from scheduler import CosineDecayScheduler
from trainer import train_epoch_or_steps


def run_extract(seed: int = 808):
    X, y = build_dataset(seed=seed, n_samples=192)
    X_train, y_train = X[:128], y[:128]
    X_val, y_val = X[128:], y[128:]

    # 1. Exact gradient accumulation equivalence (dropout_p=0.0, accum=4 vs full batch=32)
    X_eq, y_eq = X_train[:32], y_train[:32]
    m_accum = MLPClassifier(in_dim=12, hidden_dim=16, num_classes=3, dropout_p=0.0, seed=seed)
    m_full = MLPClassifier(in_dim=12, hidden_dim=16, num_classes=3, dropout_p=0.0, seed=seed)

    s_accum = CosineDecayScheduler(base_lr=0.1, total_opt_steps=4, min_lr=0.01)
    s_full = CosineDecayScheduler(base_lr=0.1, total_opt_steps=4, min_lr=0.01)

    # Note: train_epoch_or_steps shuffles with seed, so use deterministic unshuffled order check via single epoch on 32 rows?
    # Wait: if full uses micro_batch_size=32, accum_steps=1 and accum uses micro_batch_size=8, accum_steps=4 on the same permutation!
    res_accum = train_epoch_or_steps(m_accum, s_accum, X_eq, y_eq, micro_batch_size=8, accum_steps=4, epochs=1, seed=seed)
    res_full = train_epoch_or_steps(m_full, s_full, X_eq, y_eq, micro_batch_size=32, accum_steps=1, epochs=1, seed=seed)
    accum_param_diff = max(
        float(np.max(np.abs(m_accum.params[k] - m_full.params[k])))
        for k in m_accum.params
    )

    # 2. Eval mode determinism & no dropout
    m_eval = MLPClassifier(in_dim=12, hidden_dim=24, num_classes=3, dropout_p=0.4, seed=seed)
    m_eval.eval()
    p_eval_1 = m_eval.predict_proba(X_val, rng=np.random.default_rng(1))
    p_eval_2 = m_eval.predict_proba(X_val, rng=np.random.default_rng(2))
    eval_rng_diff = float(np.max(np.abs(p_eval_1 - p_eval_2)))

    m_nodrop = MLPClassifier(in_dim=12, hidden_dim=24, num_classes=3, dropout_p=0.0, seed=seed)
    m_nodrop.eval()
    p_nodrop = m_nodrop.predict_proba(X_val)
    eval_nodrop_diff = float(np.max(np.abs(p_eval_1 - p_nodrop)))

    # 3. Scheduler synchronization & full training convergence
    # 128 samples, micro_batch=16 -> 8 microbatches/epoch -> accum=4 -> 2 opt_steps/epoch -> 15 epochs = 30 opt_steps
    m_tr = MLPClassifier(in_dim=12, hidden_dim=32, num_classes=3, dropout_p=0.2, seed=seed)
    s_tr = CosineDecayScheduler(base_lr=0.25, total_opt_steps=45, min_lr=0.005)
    # Run 10 epochs = 20 opt_steps (out of 45) so LR should NOT have collapsed to min_lr!
    tr_res = train_epoch_or_steps(m_tr, s_tr, X_train, y_train, micro_batch_size=16, accum_steps=4, epochs=10, seed=seed)

    m_tr.eval()
    val_probs = m_tr.predict_proba(X_val, rng=np.random.default_rng(99))
    val_acc = float(np.mean(np.argmax(val_probs, axis=1) == y_val))

    return {
        "accum_param_diff": accum_param_diff,
        "accum_opt_steps": int(res_accum["opt_steps"]),
        "full_opt_steps": int(res_full["opt_steps"]),
        "eval_rng_diff": eval_rng_diff,
        "eval_nodrop_diff": eval_nodrop_diff,
        "sched_current_step": int(s_tr.current_step),
        "sched_expected_step": int(tr_res["opt_steps"]),
        "sched_final_lr": float(tr_res["final_lr"]),
        "val_acc": val_acc,
        "final_loss": float(tr_res["final_loss"]),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
