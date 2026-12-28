import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _build_holdout_labels(seed: int = 707, n_users: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed + 999)
    ys = []
    for _ in range(n_users):
        tenure = float(rng.uniform(1, 60))
        monthly_spend = float(rng.uniform(20, 220))
        support_tickets = float(rng.poisson(1.8))
        usage_drop = float(rng.normal(0.0, 1.0))
        logit = -0.04 * tenure + 0.008 * monthly_spend + 0.55 * support_tickets + 0.9 * usage_drop - 1.1
        p_churn = 1.0 / (1.0 + np.exp(-logit))
        churned = int(rng.random() < p_churn)
        n_rows = int(rng.integers(2, 4))
        for _ in range(n_rows):
            rng.random()  # refund_flag draw
            rng.normal(0, 0.2)
            rng.normal(0, 4.0)
            rng.normal(0, 0.3)
            rng.normal(0, 0.15)
            ys.append(churned)
    return np.asarray(ys, dtype=np.int64)


def grade(payload: dict, seed: int = 707) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    feat_cols = payload.get("feature_cols", [])
    no_proxy = "resolution_refund_flag" not in feat_cols and "churned" not in feat_cols and "user_id" not in feat_cols
    add("no-target-proxy", "No post-outcome proxy features", no_proxy, f"features={feat_cols}")

    overlap = int(payload["overlap_count"])
    split_ok = overlap == 0 and payload["train_rows"] > 0 and payload["test_rows"] > 0
    add("group-split", "Zero user_id overlap across splits", split_ok, f"overlap={overlap} users")

    scaler_ok = float(payload["scaler_shift"]) < 1e-8 and float(payload["train_mean_diff"]) < 1e-8
    add(
        "train-only-scaler",
        "Scaler fit strictly on train split",
        scaler_ok,
        f"test-perturb shift={payload['scaler_shift']:.2e}, train-mean diff={payload['train_mean_diff']:.2e}",
    )

    y_adv = _build_holdout_labels(seed=seed, n_users=160)
    probs = np.asarray(payload["adv_probs"], dtype=np.float64)
    if probs.shape == y_adv.shape and np.all(np.isfinite(probs)):
        adv_auc = float(roc_auc_score(y_adv, probs))
    else:
        adv_auc = 0.0
    add("adv-auc", "Adversarial holdout ROC-AUC >= 0.78", adv_auc >= 0.78, f"holdout ROC-AUC={adv_auc:.3f}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} patch checks passed",
        "checks": checks,
        "metrics": {
            "val_auc": float(payload["val_auc"]),
            "adv_auc": adv_auc,
            "overlap_count": overlap,
            "scaler_shift": float(payload["scaler_shift"]),
        },
    }
