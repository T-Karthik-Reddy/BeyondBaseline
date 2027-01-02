"""Bayes prior-shift threshold adjustment helper (mutant: ignore-prior-shift)."""
from __future__ import annotations


def adjust_threshold_for_prior(
    base_threshold: float,
    train_prior: float,
    deploy_prior: float,
) -> float:
    return float(base_threshold)
