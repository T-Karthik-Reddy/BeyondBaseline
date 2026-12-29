import numpy as np

import data_gen
import features
import pipeline
import splitter


def run_diagnosis():
    df = data_gen.build_dataset(seed=101, n_steps=400)

    # 1. Strict chronological split check (catches random-split)
    train_df, test_df = splitter.split_train_test(df, test_frac=0.25, seed=101)
    assert len(train_df) > 0 and len(test_df) > 0, "Empty train or test split"
    assert train_df["timestamp"].max() < test_df["timestamp"].min(), (
        "Temporal leakage: train timestamps overlap or exceed test timestamps"
    )
    assert train_df["timestamp"].is_monotonic_increasing, "Train split is not ordered"
    assert test_df["timestamp"].is_monotonic_increasing, "Test split is not ordered"

    # 2. Black-box causality check on build_features (catches centered-rolling & future-lag)
    cut = 250
    f_base = features.build_features(df)
    df_future_pert = df.copy()
    df_future_pert.loc[df_future_pert.index >= cut, "demand"] += 500.0
    f_pert = features.build_features(df_future_pert)

    cols = list(features.FEATURE_COLS)
    base_prefix = f_base[cols].iloc[:cut].to_numpy(dtype=np.float64)
    pert_prefix = f_pert[cols].iloc[:cut].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(base_prefix)), "Features contain NaN or Inf"
    assert np.allclose(base_prefix, pert_prefix, atol=1e-12), (
        "Future leakage detected: perturbing rows >= cut altered features before cut"
    )

    # 3. End-to-end model quality check
    res = pipeline.fit_and_evaluate(df, test_frac=0.25, seed=101)
    assert res["roc_auc"] >= 0.78, f"Causal model ROC-AUC too low: {res['roc_auc']:.3f}"
