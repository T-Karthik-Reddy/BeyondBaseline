import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import TARGET_COL, select_features
from splitter import split_train_test


def fit_and_evaluate(df, seed: int = 707) -> dict:
    """Leakage-free churn training pipeline."""
    train_df, test_df = split_train_test(df, test_frac=0.25, seed=seed)

    X_train_raw = select_features(train_df).to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    X_test_raw = select_features(test_df).to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    clf = LogisticRegression(random_state=seed, max_iter=500)
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": clf,
        "scaler": scaler,
        "scaler_mean": scaler.mean_.tolist(),
        "feature_cols": list(select_features(train_df).columns),
        "train_df": train_df,
        "test_df": test_df,
        "y_test_prob": probs,
        "accuracy": float(accuracy_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }
