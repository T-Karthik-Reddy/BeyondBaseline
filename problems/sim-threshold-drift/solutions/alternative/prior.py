"""Alternative valid Bayes prior-shift adjustment using explicit odds ratio."""
from __future__ import annotations


def adjust_threshold_for_prior(
    base_threshold: float,
    train_prior: float,
    deploy_prior: float,
) -> float:
    t = min(max(float(base_threshold), 1e-6), 1.0 - 1e-6)
    p_tr = min(max(float(train_prior), 1e-6), 1.0 - 1e-6)
    p_de = min(max(float(deploy_prior), 1e-6), 1.0 - 1e-6)
    odds_ratio = (p_tr / (1.0 - p_tr)) / (p_de / (1.0 - p_de))
    adj_odds = (t / (1.0 - t)) * odds_ratio
    return float(adj_odds / (1.0 + adj_odds))
