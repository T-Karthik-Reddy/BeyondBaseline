import math


class CosineDecayScheduler:
    def __init__(self, base_lr: float = 0.18, total_opt_steps: int = 30, min_lr: float = 0.005):
        self.base_lr = float(base_lr)
        self.total_opt_steps = max(1, int(total_opt_steps))
        self.min_lr = float(min_lr)
        self.current_step = 0

    def get_lr(self) -> float:
        progress = min(1.0, self.current_step / float(self.total_opt_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine

    def on_microbatch(self, is_update_step: bool) -> float:
        # BUG: steps the scheduler on EVERY microbatch, ignoring is_update_step!
        _ = is_update_step
        self.current_step += 1
        return self.get_lr()
