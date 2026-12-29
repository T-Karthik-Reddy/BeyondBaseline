import numpy as np

import data_gen
import pipeline
import splitter
import threshold


def run_diagnosis():
    df = data_gen.build_fraud_dataset(seed=303, n_samples=4000)
    global_rate = float(df["is_fraud"].mean())

    # 1. Stratified split check (catches unstratified-split)
    train_df, val_df, test_df = splitter.split_data(df, seed=303)
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        rate = float(part["is_fraud"].mean())
        assert abs(rate - global_rate) <= 0.006, (
            f"Unstratified {name} fraud rate {rate:.4f} differs from global {global_rate:.4f}"
        )

    # 2. Avoid accuracy trap on 98:2 imbalanced validation probabilities (catches accuracy-trap)
    rng = np.random.default_rng(303)
    y_syn = (rng.random(1000) < 0.02).astype(np.int64)
    p_syn = np.where(y_syn == 1, rng.uniform(0.30, 0.72, 1000), rng.uniform(0.02, 0.40, 1000))
    t_syn = threshold.select_threshold(y_syn, p_syn, max_alert_rate=0.08)
    syn_preds = (p_syn >= t_syn).astype(np.int64)
    syn_recall = float(np.sum((syn_preds == 1) & (y_syn == 1)) / max(1, np.sum(y_syn == 1)))
    assert syn_recall >= 0.70, f"Threshold {t_syn:.3f} fell into accuracy trap (recall={syn_recall:.3f})"

    # 3. Validation-only threshold selection check (catches train-threshold-fit)
    res1 = pipeline.train_and_tune(train_df, val_df, seed=303, max_alert_rate=0.08)
    val_shifted = val_df.copy()
    val_shifted["amount_z"] = val_shifted["amount_z"] + 2.5
    val_shifted["velocity_1h"] = val_shifted["velocity_1h"] + 2.5
    res2 = pipeline.train_and_tune(train_df, val_shifted, seed=303, max_alert_rate=0.08)
    assert abs(res1["threshold"] - res2["threshold"]) > 1e-3, (
        "Threshold did not respond to validation set shift (likely tuned on train split)"
    )

    # 4. End-to-end alert queue cap & recall/precision check
    out = pipeline.fit_and_evaluate(df, seed=303, max_alert_rate=0.08)
    assert out["alert_rate"] <= 0.08, f"Alert rate {out['alert_rate']:.3f} exceeds 0.08 cap"
    assert out["recall"] >= 0.72, f"Recall {out['recall']:.3f} < 0.72"
    assert out["precision"] >= 0.35, f"Precision {out['precision']:.3f} < 0.35"
