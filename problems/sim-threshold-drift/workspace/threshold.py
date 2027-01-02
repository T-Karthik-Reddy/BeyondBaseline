"""Threshold selection and deployment adjustment pipeline."""
from __future__ import annotations

import numpy as np

from metrics import precision_recall_f1
from prior import adjust_threshold_for_prior
from selector import select_best_threshold


def run_threshold_pipeline(
    train_scores: np.ndarray,
    train_labels: np.ndarray,
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    candidates: list[float],
    train_prior: float,
    deploy_prior: float,
) -> dict:
    """Tune threshold on validation, adjust for prior shift, and report validation metrics."""
    base_t = select_best_threshold(train_scores, train_labels, val_scores, val_labels, candidates)
    deploy_t = adjust_threshold_for_prior(base_t, train_prior=train_prior, deploy_prior=deploy_prior)
    val_preds = (np.asarray(val_scores, dtype=float) >= base_t).astype(int)
    metrics = precision_recall_f1(val_labels, val_preds)
    return {
        "base_threshold": float(base_t),
        "deploy_threshold": float(deploy_t),
        "val_metrics": metrics,
    }
