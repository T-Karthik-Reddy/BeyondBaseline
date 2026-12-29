import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data_gen
import features
import splitter


def fit_and_evaluate(df, test_frac: float = 0.25, seed: int = 101) -> dict:
    feat_df = features.build_features(df)
    train_df, test_df = splitter.split_train_test(feat_df, test_frac=test_frac, seed=seed)

    cols = list(features.FEATURE_COLS)
    X_train = train_df[cols].to_numpy(dtype=np.float64)
    y_train = train_df["spike_next_hour"].to_numpy(dtype=np.int64)
    X_test = test_df[cols].to_numpy(dtype=np.float64)
    y_test = test_df["spike_next_hour"].to_numpy(dtype=np.int64)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "model": clf,
        "feature_cols": cols,
        "train_df": train_df,
        "test_df": test_df,
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "accuracy": float(accuracy_score(y_test, preds)),
    }


if __name__ == "__main__":
    raw = data_gen.build_dataset(seed=101)
    res = fit_and_evaluate(raw, seed=101)
    print(f"ROC-AUC={res['roc_auc']:.4f}, Accuracy={res['accuracy']:.4f}")
