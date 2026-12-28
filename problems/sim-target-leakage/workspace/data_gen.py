import numpy as np
import pandas as pd


def build_dataset(seed: int = 707, n_users: int = 400) -> pd.DataFrame:
    """Generate a synthetic multi-event customer churn dataset."""
    rng = np.random.default_rng(seed)
    rows = []
    for uid in range(n_users):
        tenure = float(rng.uniform(1, 60))
        monthly_spend = float(rng.uniform(20, 220))
        support_tickets = float(rng.poisson(1.8))
        usage_drop = float(rng.normal(0.0, 1.0))
        # Underlying churn risk
        logit = -0.04 * tenure + 0.008 * monthly_spend + 0.55 * support_tickets + 0.9 * usage_drop - 1.1
        p_churn = 1.0 / (1.0 + np.exp(-logit))
        churned = int(rng.random() < p_churn)
        # 2 to 3 snapshot rows per user (causes duplicate user leakage if row-split)
        n_rows = int(rng.integers(2, 4))
        for k in range(n_rows):
            # Post-churn outcome column only recorded AFTER churn occurs
            refund_flag = float(churned if rng.random() < 0.97 else 1 - churned)
            rows.append({
                "user_id": f"u_{uid:04d}",
                "tenure_months": max(1.0, tenure + k * 0.5 + float(rng.normal(0, 0.2))),
                "monthly_spend": max(10.0, monthly_spend + float(rng.normal(0, 4.0))),
                "support_tickets_30d": max(0.0, support_tickets + float(rng.normal(0, 0.3))),
                "usage_drop_ratio": usage_drop + float(rng.normal(0, 0.15)),
                "resolution_refund_flag": refund_flag,
                "churned": churned,
            })
    return pd.DataFrame(rows)
