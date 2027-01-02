import json
import time
import numpy as np


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[pos]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)

from data_gen import (
    KNOWN_CATEGORIES,
    build_drifted_batch,
    build_reference_batch,
    build_streaming_batches,
)
from encoder import OnlineCategoryEncoder
from monitor import DriftMonitor
from serving import RiskServingPipeline


def run_extract(seed: int = 1111):
    # 1. Encoder OOV / null check
    enc = OnlineCategoryEncoder(categories=KNOWN_CATEGORIES, max_state_size=64)
    encoded = enc.transform(["retail", "grocery", "crypto_exchange", None, float("nan")]).tolist()

    # 2. PSI Monitor check
    rng = np.random.default_rng(seed)
    ref_arr = rng.normal(0.0, 1.0, size=500)
    id_arr = rng.normal(0.0, 1.0, size=300)
    ood_arr = np.concatenate([rng.normal(3.5, 1.2, size=270), np.full(30, np.nan)])
    mon = DriftMonitor(n_bins=10)
    mon.fit(ref_arr)
    psi_id = float(mon.compute_psi(id_arr))
    psi_ood = float(mon.compute_psi(ood_arr))

    # 3. Serving pipeline check (clean vs drifted)
    ref_df = build_reference_batch(seed=seed, n=400)
    clean_val_df = build_reference_batch(seed=seed + 101, n=240)
    drifted_df = build_drifted_batch(seed=seed, n=240)

    pipe = RiskServingPipeline(psi_threshold=0.25, max_state_size=64)
    pipe.fit(ref_df)

    clean_res = pipe.predict_batch(clean_val_df)
    clean_probs = np.asarray(clean_res["probs"], dtype=np.float64)
    clean_auc = (
        float(_roc_auc_score(clean_val_df["risk_label"].to_numpy(), clean_probs))
        if np.all(np.isfinite(clean_probs))
        else 0.0
    )

    drift_res = pipe.predict_batch(drifted_df)
    drift_probs = np.asarray(drift_res["probs"], dtype=np.float64)
    drift_probs_valid = bool(
        np.all(np.isfinite(drift_probs)) and np.all((drift_probs >= 0.0) & (drift_probs <= 1.0))
    )

    # 4. Constraint Shift #3: Streaming Transform Cap (latency & bounded state <= 64)
    stream_batches = build_streaming_batches(seed=seed, n_batches=35, batch_size=150)
    stream_pipe = RiskServingPipeline(psi_threshold=0.25, max_state_size=64)
    stream_pipe.fit(ref_df)

    max_enc_state = 0
    max_pipe_state = 0
    t0 = time.perf_counter()
    for batch in stream_batches:
        _ = stream_pipe.predict_batch(batch)
        enc_state = getattr(stream_pipe.encoder, "state", {})
        pipe_state = getattr(stream_pipe, "state", [])
        max_enc_state = max(max_enc_state, len(enc_state))
        max_pipe_state = max(max_pipe_state, len(pipe_state))
    stream_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "encoded_sample": encoded,
        "unk_idx": int(enc.unk_idx),
        "psi_id": psi_id,
        "psi_ood": psi_ood,
        "clean_fallback": bool(clean_res["fallback_triggered"]),
        "clean_auc": clean_auc,
        "drift_fallback": bool(drift_res["fallback_triggered"]),
        "drift_max_psi": float(drift_res["max_psi"]),
        "drift_probs_valid": drift_probs_valid,
        "drift_review_rate": float(drift_res["review_rate"]),
        "max_enc_state": int(max_enc_state),
        "max_pipe_state": int(max_pipe_state),
        "elapsed_ms": float(stream_ms),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
