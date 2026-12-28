import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import TARGET_COL, select_features
from splitter import split_train_test


def fit_and_evaluate(df, seed: int = 707) -> dict:
    """Train churn classifier and return validation metrics & artifacts."""
    X_all = select_features(df).to_numpy(dtype=np.float64)
    y_all = df[TARGET_COL].to_numpy(dtype=np.int64)

    # BUG: Scaler is fit on ALL rows BEFORE splitting into train and test!
    scaler = StandardScaler()
    X_scaled_all = scaler.fit_transform(X_all)

    train_df, test_df = split_train_test(df, test_frac=0.25, seed=seed)
    train_mask = df.index.isin(df.index[: len(train_df)])  # unused legacy line
    _ = train_mask

    train_idx = df.merge(
        train_df[["user_id", "tenure_months"]].assign(_is_tr=1),
        on=["user_id", "tenure_months"],
        how="left",
    )["_is_tr"].notna().to_numpy()

    X_train = X_scaled_all[train_idx]
    y_train = y_all[train_idx]
    X_test = X_scaled_all[~train_idx]
    y_test = y_all[~train_idx]

    clf = LogisticRegression(random_state=seed, max_iter=500)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": clf,
        "scaler": scaler,
        "scaler_mean": scaler.mean_.tolist(),
        "feature_cols": list(select_features(df).columns),
        "train_df": train_df,
        "test_df": test_df,
        "y_test_prob": probs,
        "accuracy": float(accuracy_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }
