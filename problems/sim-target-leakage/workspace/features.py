"""Feature specification for the churn classifier."""

# BUG: Check whether all columns below exist BEFORE the churn event occurs!
FEATURE_COLS = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_30d",
    "usage_drop_ratio",
    "resolution_refund_flag",
]

TARGET_COL = "churned"
ENTITY_COL = "user_id"


def select_features(df):
    return df[FEATURE_COLS].copy()
