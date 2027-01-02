"""Bayes prior-shift threshold adjustment helper (fixed)."""
from __future__ import annotations

import math


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def adjust_threshold_for_prior(
    base_threshold: float,
    train_prior: float,
    deploy_prior: float,
) -> float:
    """Adjust a probability threshold from train_prior to deploy_prior via log-odds.

    If a model outputs calibrated P(y=1 | x, train), then under label shift to
    deploy_prior the equivalent cutoff on the raw score is:
        logit(t_adj) = logit(t_base) + logit(train_prior) - logit(deploy_prior)
    """
    t = min(max(float(base_threshold), 1e-6), 1.0 - 1e-6)
    p_tr = min(max(float(train_prior), 1e-6), 1.0 - 1e-6)
    p_de = min(max(float(deploy_prior), 1e-6), 1.0 - 1e-6)
    return float(_sigmoid(_logit(t) + _logit(p_tr) - _logit(p_de)))
