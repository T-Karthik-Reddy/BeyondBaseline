import json
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

import data_gen
import pipeline
import splitter


def run_extract(seed: int = 303):
    df = data_gen.build_fraud_dataset(seed=seed, n_samples=5000)
    global_rate = float(df["is_fraud"].mean())

    train_df, val_df, test_df = splitter.split_data(df, seed=seed)
    split_rates = {
        "train": float(train_df["is_fraud"].mean()) if len(train_df) else -1.0,
        "val": float(val_df["is_fraud"].mean()) if len(val_df) else -1.0,
        "test": float(test_df["is_fraud"].mean()) if len(test_df) else -1.0,
    }
    max_rate_diff = max(abs(r - global_rate) for r in split_rates.values())

    # Check if threshold responds to validation data shift (catches train-threshold-fit)
    res_base = pipeline.train_and_tune(train_df, val_df, seed=seed, max_alert_rate=0.08)
    val_shifted = val_df.copy()
    val_shifted["amount_z"] = val_shifted["amount_z"] + 2.5
    val_shifted["velocity_1h"] = val_shifted["velocity_1h"] + 2.5
    res_shifted = pipeline.train_and_tune(train_df, val_shifted, seed=seed, max_alert_rate=0.08)
    threshold_val_sensitivity = abs(float(res_base["threshold"]) - float(res_shifted["threshold"]))

    # Evaluate on unseen holdout fraud traffic
    holdout_df = data_gen.build_fraud_dataset(seed=seed + 500, n_samples=3000)
    cols = list(data_gen.FEATURE_COLS)
    X_hold = holdout_df[cols].to_numpy(dtype=np.float64)
    y_hold = holdout_df["is_fraud"].to_numpy(dtype=np.int64)
    hold_probs = res_base["model"].predict_proba(X_hold)[:, 1]
    hold_preds = (hold_probs >= res_base["threshold"]).astype(np.int64)

    hold_recall = float(recall_score(y_hold, hold_preds, zero_division=0))
    hold_precision = float(precision_score(y_hold, hold_preds, zero_division=0))
    hold_f1 = float(f1_score(y_hold, hold_preds, zero_division=0))
    hold_alert_rate = float(np.mean(hold_preds))

    eval_out = pipeline.fit_and_evaluate(df, seed=seed, max_alert_rate=0.08)

    return {
        "global_rate": global_rate,
        "max_rate_diff": float(max_rate_diff),
        "threshold_val_sensitivity": float(threshold_val_sensitivity),
        "chosen_threshold": float(res_base["threshold"]),
        "hold_recall": hold_recall,
        "hold_precision": hold_precision,
        "hold_f1": hold_f1,
        "hold_alert_rate": hold_alert_rate,
        "test_recall": float(eval_out["recall"]),
        "test_precision": float(eval_out["precision"]),
        "test_alert_rate": float(eval_out["alert_rate"]),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
