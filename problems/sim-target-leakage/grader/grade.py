import numpy as np


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U with average ranks for ties (pure NumPy)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y[order] == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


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
        adv_auc = float(_roc_auc_binary(y_adv, probs))
    else:
        adv_auc = 0.0
    add("adv-auc", "Adversarial holdout ROC-AUC >= 0.70", adv_auc >= 0.70, f"holdout ROC-AUC={adv_auc:.3f}")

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
