import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data_gen
import splitter
import threshold


def train_and_tune(train_df, val_df, seed: int = 303, max_alert_rate: float = 0.08) -> dict:
    cols = list(data_gen.FEATURE_COLS)
    X_train = train_df[cols].to_numpy(dtype=np.float64)
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int64)
    X_val = val_df[cols].to_numpy(dtype=np.float64)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int64)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )
    clf.fit(X_train, y_train)

    # BUG (train-threshold-fit): tunes threshold on training probabilities instead of validation!
    train_probs = clf.predict_proba(X_train)[:, 1]
    val_probs = clf.predict_proba(X_val)[:, 1]
    chosen_t = threshold.select_threshold(y_train, train_probs, max_alert_rate=max_alert_rate)
    return {
        "model": clf,
        "threshold": float(chosen_t),
        "val_probs": val_probs,
    }


def fit_and_evaluate(df, seed: int = 303, max_alert_rate: float = 0.08) -> dict:
    train_df, val_df, test_df = splitter.split_data(df, seed=seed)
    res = train_and_tune(train_df, val_df, seed=seed, max_alert_rate=max_alert_rate)
    clf = res["model"]
    t = res["threshold"]

    cols = list(data_gen.FEATURE_COLS)
    X_test = test_df[cols].to_numpy(dtype=np.float64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)
    test_probs = clf.predict_proba(X_test)[:, 1]
    preds = (test_probs >= t).astype(np.int64)

    return {
        "model": clf,
        "threshold": t,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "alert_rate": float(np.mean(preds)),
    }


if __name__ == "__main__":
    df = data_gen.build_fraud_dataset(seed=303)
    out = fit_and_evaluate(df, seed=303)
    print(f"acc={out['accuracy']:.3f}, recall={out['recall']:.3f}, prec={out['precision']:.3f}, alert_rate={out['alert_rate']:.3f}")
