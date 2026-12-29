"""Write diagnostic checks in run_diagnosis() that PASS on the clean codebase and FAIL on every mutant."""

import data_gen
import pipeline


def run_diagnosis():
    df = data_gen.build_dataset(seed=101)
    res = pipeline.fit_and_evaluate(df, seed=101)
    # Naive smoke check only verifies ROC-AUC > 0.65 (misses all 3 temporal leakage bugs!)
    assert res["roc_auc"] > 0.65, f"Unexpectedly low ROC-AUC: {res['roc_auc']}"
