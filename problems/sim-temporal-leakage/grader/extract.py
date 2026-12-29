import json
import numpy as np

import data_gen
import features
import pipeline
import splitter


def run_extract(seed: int = 101):
    df = data_gen.build_dataset(seed=seed, n_steps=600)
    train_df, test_df = splitter.split_train_test(df, test_frac=0.25, seed=seed)

    chronological_ok = bool(
        len(train_df) > 0
        and len(test_df) > 0
        and train_df["timestamp"].max() < test_df["timestamp"].min()
        and train_df["timestamp"].is_monotonic_increasing
        and test_df["timestamp"].is_monotonic_increasing
    )

    # Future perturbation causality test on build_features
    cut = 420
    f_base = features.build_features(df)
    df_pert = df.copy()
    df_pert.loc[df_pert.index >= cut, "demand"] += 500.0
    f_pert = features.build_features(df_pert)

    cols = list(features.FEATURE_COLS)
    arr_base = f_base[cols].iloc[:cut].to_numpy(dtype=np.float64)
    arr_pert = f_pert[cols].iloc[:cut].to_numpy(dtype=np.float64)
    finite_ok = bool(np.all(np.isfinite(arr_base)))
    future_leak_diff = float(np.max(np.abs(arr_base - arr_pert))) if finite_ok else float("inf")

    res = pipeline.fit_and_evaluate(df, test_frac=0.25, seed=seed)
    res_train = res["train_df"]
    res_test = res["test_df"]
    pipeline_chronological_ok = bool(
        len(res_train) > 0
        and len(res_test) > 0
        and res_train["timestamp"].max() < res_test["timestamp"].min()
    )

    return {
        "chronological_ok": chronological_ok and pipeline_chronological_ok,
        "train_rows": int(len(res_train)),
        "test_rows": int(len(res_test)),
        "finite_ok": finite_ok,
        "future_leak_diff": future_leak_diff,
        "val_roc_auc": float(res["roc_auc"]),
        "val_acc": float(res["accuracy"]),
        "feature_cols": cols,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
