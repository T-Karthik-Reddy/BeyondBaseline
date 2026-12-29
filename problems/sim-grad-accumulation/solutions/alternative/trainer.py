import numpy as np


def train_epoch_or_steps(
    model,
    scheduler,
    X: np.ndarray,
    y: np.ndarray,
    micro_batch_size: int = 16,
    accum_steps: int = 4,
    epochs: int = 12,
    seed: int = 808,
) -> dict:
    """Alternative valid trainer pre-scaling each microbatch gradient by 1 / window_len."""
    rng = np.random.default_rng(seed)
    n = len(X)
    model.train()

    opt_steps = 0
    losses = []

    for _ep in range(epochs):
        perm = rng.permutation(n)
        batches = [perm[s : s + micro_batch_size] for s in range(0, n, micro_batch_size)]
        for win_start in range(0, len(batches), accum_steps):
            window = batches[win_start : win_start + accum_steps]
            scale = 1.0 / float(len(window))
            grad_acc = {k: np.zeros_like(v) for k, v in model.params.items()}

            for idx_pos, idx in enumerate(window):
                loss, grads = model.loss_and_grads(X[idx], y[idx], rng=rng)
                losses.append(loss)
                for k in grad_acc:
                    grad_acc[k] += grads[k] * scale
                is_last = idx_pos == len(window) - 1
                if is_last:
                    lr = scheduler.get_lr()
                    for k in model.params:
                        model.params[k] = model.params[k] - lr * grad_acc[k]
                    opt_steps += 1
                    scheduler.on_microbatch(True)
                else:
                    scheduler.on_microbatch(False)

    return {
        "final_loss": float(losses[-1]) if losses else 0.0,
        "opt_steps": int(opt_steps),
        "final_lr": float(scheduler.get_lr()),
    }
