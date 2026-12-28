import numpy as np


def check_pipeline(build_dataset, split_train_test, fit_and_evaluate, feature_cols):
    df = build_dataset(seed=707)

    # 1. Target proxy leakage check
    assert "resolution_refund_flag" not in feature_cols, "Post-outcome proxy feature leaked"
    for col in feature_cols:
        corr = abs(float(np.corrcoef(df[col].to_numpy(dtype=float), df["churned"].to_numpy(dtype=float))[0, 1]))
        assert corr < 0.85, f"Feature {col} suspiciously correlated with target ({corr:.3f})"

    # 2. Duplicate entity overlap check
    train_df, test_df = split_train_test(df, test_frac=0.25, seed=707)
    overlap = set(train_df["user_id"]).intersection(set(test_df["user_id"]))
    assert len(overlap) == 0, f"Duplicate user_ids across train/test: {len(overlap)}"

    # 3. Preprocessing leakage check (black-box perturbation of test rows)
    res_base = fit_and_evaluate(df, seed=707)
    df_pert = df.copy()
    test_users = set(res_base["test_df"]["user_id"])
    df_pert.loc[df_pert["user_id"].isin(test_users), "monthly_spend"] += 10000.0
    res_pert = fit_and_evaluate(df_pert, seed=707)
    base_mean = np.asarray(res_base["scaler_mean"], dtype=float)
    pert_mean = np.asarray(res_pert["scaler_mean"], dtype=float)
    assert np.allclose(base_mean, pert_mean, atol=1e-9), "Scaler mean shifted when perturbing test rows (fit before split!)"
