import json
import numpy as np

from metrics import precision_recall_f1
from prior import adjust_threshold_for_prior
from threshold import run_threshold_pipeline


def run_extract(seed: int = 910):
    deploy_prior = 0.75 + 0.05 * (seed % 2)
    train_scores = np.array([0.1, 0.35, 0.55, 0.85, 0.92])
    train_labels = np.array([0, 1, 1, 1, 1])  # best at 0.3
    val_scores = np.array([0.1, 0.35, 0.55, 0.85, 0.92])
    val_labels = np.array([0, 0, 0, 1, 1])    # best at 0.75
    candidates = [0.3, 0.75, 0.99]

    pipe = run_threshold_pipeline(
        train_scores=train_scores,
        train_labels=train_labels,
        val_scores=val_scores,
        val_labels=val_labels,
        candidates=candidates,
        train_prior=0.5,
        deploy_prior=deploy_prior,
    )
    adj_low = adjust_threshold_for_prior(base_threshold=0.5, train_prior=0.5, deploy_prior=0.2)
    try:
        zero_pred = precision_recall_f1(np.array([0, 1, 1]), np.array([0, 0, 0]))
    except ZeroDivisionError:
        zero_pred = {"error": "ZeroDivisionError"}
    try:
        zero_true = precision_recall_f1(np.array([0, 0, 0]), np.array([0, 1, 0]))
    except ZeroDivisionError:
        zero_true = {"error": "ZeroDivisionError"}

    return {
        "deploy_prior": deploy_prior,
        "pipe": pipe,
        "adj_low": float(adj_low),
        "zero_pred": zero_pred,
        "zero_true": zero_true,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
