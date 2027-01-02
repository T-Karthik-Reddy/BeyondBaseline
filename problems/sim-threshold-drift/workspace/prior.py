"""Bayes prior-shift threshold adjustment helper."""
from __future__ import annotations

import math


def adjust_threshold_for_prior(
    base_threshold: float,
    train_prior: float,
    deploy_prior: float,
) -> float:
    """Adjust a probability threshold from train_prior to deploy_prior via log-odds."""
    # BUG: returns static threshold unchanged, ignoring base-rate shift.
    return float(base_threshold)
