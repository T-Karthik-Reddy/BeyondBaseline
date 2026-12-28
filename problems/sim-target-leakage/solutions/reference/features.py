"""Clean feature specification without post-outcome leakage."""

FEATURE_COLS = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_30d",
    "usage_drop_ratio",
]

TARGET_COL = "churned"
ENTITY_COL = "user_id"


def select_features(df):
    return df[FEATURE_COLS].copy()
