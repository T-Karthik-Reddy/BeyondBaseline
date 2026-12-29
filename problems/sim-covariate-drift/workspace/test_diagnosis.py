"""Write checks in run_diagnosis() that PASS on the clean repo and FAIL on each mutant."""
from data_gen import build_reference_batch
from serving import RiskServingPipeline


def run_diagnosis():
    ref_df = build_reference_batch(seed=1111, n=200)
    pipe = RiskServingPipeline()
    pipe.fit(ref_df)
    res = pipe.predict_batch(ref_df.iloc[:40])

    # Starter smoke check only verifies output length (misses all 3 bugs!)
    assert len(res["probs"]) == 40, "Expected 40 predicted probabilities"


if __name__ == "__main__":
    run_diagnosis()
