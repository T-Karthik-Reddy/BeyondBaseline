import numpy as np

from data_gen import build_dataset
from model import MLPClassifier
from scheduler import CosineDecayScheduler
from trainer import train_epoch_or_steps


def run_diagnosis():
    X, y = build_dataset(seed=808, n_samples=64)

    # 1. Check gradient accumulation equivalence against full-batch step (unscaled-accum mutant)
    m_acc = MLPClassifier(in_dim=12, hidden_dim=16, num_classes=3, dropout_p=0.0, seed=808)
    m_full = MLPClassifier(in_dim=12, hidden_dim=16, num_classes=3, dropout_p=0.0, seed=808)
    s_acc = CosineDecayScheduler(base_lr=0.1, total_opt_steps=4, min_lr=0.01)
    s_full = CosineDecayScheduler(base_lr=0.1, total_opt_steps=4, min_lr=0.01)

    train_epoch_or_steps(m_acc, s_acc, X[:32], y[:32], micro_batch_size=8, accum_steps=4, epochs=1, seed=808)
    train_epoch_or_steps(m_full, s_full, X[:32], y[:32], micro_batch_size=32, accum_steps=1, epochs=1, seed=808)
    for k in m_acc.params:
        assert np.allclose(m_acc.params[k], m_full.params[k], atol=1e-8), (
            f"Accumulated update diverged from full-batch update on {k} (unscaled gradients?)"
        )

    # 2. Check eval() disables dropout deterministically (dropout-in-eval mutant)
    m_eval = MLPClassifier(in_dim=12, hidden_dim=16, num_classes=3, dropout_p=0.4, seed=808)
    m_eval.eval()
    p1 = m_eval.predict_proba(X[:16], rng=np.random.default_rng(1))
    p2 = m_eval.predict_proba(X[:16], rng=np.random.default_rng(2))
    assert np.allclose(p1, p2, atol=1e-10), "eval() predictions varied across RNG seeds (dropout still active!)"

    # 3. Check scheduler only advances on optimizer update steps (scheduler-per-microstep mutant)
    sched = CosineDecayScheduler(base_lr=0.2, total_opt_steps=10, min_lr=0.01)
    for i in range(8):
        sched.on_microbatch((i + 1) % 4 == 0)
    assert sched.current_step == 2, f"Expected 2 optimizer steps after 8 microbatches (accum=4), got {sched.current_step}"


if __name__ == "__main__":
    run_diagnosis()
