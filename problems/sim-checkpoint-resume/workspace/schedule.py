"""Warmup, then cosine decay. This file is correct; do not change it."""
import math


def learning_rate(step, base_lr=0.05, warmup=10, total=60):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
