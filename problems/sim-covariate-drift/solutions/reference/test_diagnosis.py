import numpy as np

from data_gen import KNOWN_CATEGORIES, build_drifted_batch, build_reference_batch
from encoder import OnlineCategoryEncoder
from monitor import DriftMonitor
from serving import RiskServingPipeline


def run_diagnosis():
    # 1. Check unseen / null category does NOT collide with index 0 (unseen-cat-zero mutant)
    enc = OnlineCategoryEncoder(categories=KNOWN_CATEGORIES, max_state_size=64)
    idx = enc.transform(["retail", "crypto_unknown", None, float("nan")])
    assert idx[0] == 0, "Known category 'retail' should map to 0"
    assert idx[1] == enc.unk_idx and idx[1] != 0, f"Unseen category collided with class 0: {idx[1]}"
    assert idx[2] == enc.unk_idx and idx[2] != 0, f"None category collided with class 0: {idx[2]}"
    assert idx[3] == enc.unk_idx and idx[3] != 0, f"NaN category collided with class 0: {idx[3]}"

    # 2. Check PSI monitor catches mean shift and NaNs cleanly (broken-psi-monitor mutant)
    rng = np.random.default_rng(1111)
    ref = rng.normal(0.0, 1.0, size=300)
    shifted = np.concatenate([rng.normal(4.0, 1.0, size=270), np.full(30, np.nan)])
    mon = DriftMonitor(n_bins=10).fit(ref)
    psi_val = mon.compute_psi(shifted)
    assert np.isfinite(psi_val) and psi_val > 0.25, f"PSI monitor failed to detect severe shift: {psi_val}"

    # 3. Check serving pipeline triggers drift fallback (no-drift-fallback mutant)
    ref_df = build_reference_batch(seed=1111, n=300)
    drifted_df = build_drifted_batch(seed=1111, n=200)
    pipe = RiskServingPipeline(psi_threshold=0.25, max_state_size=64).fit(ref_df)
    res_clean = pipe.predict_batch(ref_df.iloc[:100])
    res_drift = pipe.predict_batch(drifted_df)
    assert not res_clean["fallback_triggered"], "Clean baseline batch falsely triggered fallback"
    assert res_drift["fallback_triggered"], "Severely drifted batch failed to trigger fallback"


if __name__ == "__main__":
    run_diagnosis()
