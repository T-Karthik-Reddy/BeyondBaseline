"""Write diagnostic checks in run_diagnosis() that PASS on the clean codebase and FAIL on every mutant."""

import data_gen
import pipeline


def run_diagnosis():
    df = data_gen.build_fraud_dataset(seed=303)
    res = pipeline.fit_and_evaluate(df, seed=303)
    # Naive smoke check only inspects accuracy (misses all 3 bugs!)
    assert res["accuracy"] > 0.85, f"Accuracy unexpectedly low: {res['accuracy']}"
