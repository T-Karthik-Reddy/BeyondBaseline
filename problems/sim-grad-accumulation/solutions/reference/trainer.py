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
    """Train model using properly averaged gradient accumulation and cosine LR scheduling."""
    rng = np.random.default_rng(seed)
    n = len(X)
    model.train()

    grad_acc = {k: np.zeros_like(v) for k, v in model.params.items()}
    micro_in_window = 0
    opt_steps = 0
    losses = []

    for _ep in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, micro_batch_size):
            idx = perm[start : start + micro_batch_size]
            xb, yb = X[idx], y[idx]
            loss, grads = model.loss_and_grads(xb, yb, rng=rng)
            losses.append(loss)

            for k in grad_acc:
                grad_acc[k] += grads[k]
            micro_in_window += 1

            is_last_batch = (start + micro_batch_size) >= n
            is_update_step = (micro_in_window == accum_steps) or is_last_batch

            if is_update_step:
                lr = scheduler.get_lr()
                inv_count = 1.0 / float(micro_in_window)
                for k in model.params:
                    model.params[k] = model.params[k] - lr * (grad_acc[k] * inv_count)
                    grad_acc[k].fill(0.0)
                micro_in_window = 0
                opt_steps += 1
                scheduler.on_microbatch(True)
            else:
                scheduler.on_microbatch(False)

    return {
        "final_loss": float(losses[-1]) if losses else 0.0,
        "opt_steps": int(opt_steps),
        "final_lr": float(scheduler.get_lr()),
    }
