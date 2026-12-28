import json
import numpy as np
import pandas as pd

import data_gen
import features
import splitter
import pipeline


def run_extract(seed: int = 707):
    df = data_gen.build_dataset(seed=seed, n_users=400)
    train_df, test_df = splitter.split_train_test(df, test_frac=0.25, seed=seed)

    # Check entity overlap
    overlap_count = len(set(train_df["user_id"]).intersection(set(test_df["user_id"])))
    feat_cols = list(features.select_features(df).columns)

    # Run base pipeline
    res = pipeline.fit_and_evaluate(df, seed=seed)

    # Perturbation test for preprocessing leakage (Worker A sends only numeric diff; Worker B judges!)
    df_pert = df.copy()
    test_users = set(res["test_df"]["user_id"])
    df_pert.loc[df_pert["user_id"].isin(test_users), "monthly_spend"] += 10000.0
    res_pert = pipeline.fit_and_evaluate(df_pert, seed=seed)

    base_mean = np.asarray(res["scaler_mean"], dtype=np.float64)
    pert_mean = np.asarray(res_pert["scaler_mean"], dtype=np.float64)
    scaler_shift = float(np.max(np.abs(base_mean - pert_mean))) if base_mean.shape == pert_mean.shape else float("inf")

    # Compute out-of-distribution generalization score on clean unseen users (without refund column!)
    df_holdout = data_gen.build_dataset(seed=seed + 999, n_users=160)
    # Remove refund flag value signal by randomizing it so leaky models get caught!
    rng = np.random.default_rng(seed + 1234)
    df_holdout_adv = df_holdout.copy()
    df_holdout_adv["resolution_refund_flag"] = rng.integers(0, 2, size=len(df_holdout_adv)).astype(float)

    X_adv_raw = features.select_features(df_holdout_adv).to_numpy(dtype=np.float64)
    model = res["model"]
    # Support sklearn Pipeline or separate scaler + model
    if hasattr(model, "named_steps"):
        probs_adv = model.predict_proba(X_adv_raw)[:, 1]
    else:
        X_adv = res["scaler"].transform(X_adv_raw)
        probs_adv = model.predict_proba(X_adv)[:, 1]

    # True train mean check
    true_train_mean = features.select_features(res["train_df"]).to_numpy(dtype=np.float64).mean(axis=0)
    train_mean_diff = float(np.max(np.abs(base_mean - true_train_mean))) if base_mean.shape == true_train_mean.shape else float("inf")

    return {
        "feature_cols": feat_cols,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "overlap_count": int(overlap_count),
        "val_auc": float(res["roc_auc"]),
        "val_acc": float(res["accuracy"]),
        "scaler_shift": scaler_shift,
        "train_mean_diff": train_mean_diff,
        "adv_probs": np.asarray(probs_adv, dtype=np.float64).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
