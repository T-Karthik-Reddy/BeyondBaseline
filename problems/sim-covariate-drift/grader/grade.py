import math


def grade(payload: dict, seed: int = 1111, ref_elapsed_ms: float | None = None) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    enc = payload.get("encoded_sample", [])
    unk_idx = int(payload.get("unk_idx", -1))
    cat_ok = (
        len(enc) == 5
        and enc[0] == 0
        and enc[1] == 1
        and enc[2] == unk_idx and enc[2] != 0
        and enc[3] == unk_idx and enc[3] != 0
        and enc[4] == unk_idx and enc[4] != 0
    )
    add(
        "safe-unseen-cat",
        "Unseen & null categories map to dedicated OOV index (!= 0)",
        cat_ok,
        f"encoded={enc}, unk_idx={unk_idx}",
    )

    psi_id = float(payload.get("psi_id", float("nan")))
    psi_ood = float(payload.get("psi_ood", float("nan")))
    psi_ok = (
        math.isfinite(psi_id)
        and math.isfinite(psi_ood)
        and 0.0 <= psi_id < 0.18
        and psi_ood >= 0.25
    )
    add(
        "accurate-psi",
        "PSI uses fixed baseline bins and captures NaN/mean shift",
        psi_ok,
        f"psi_id={psi_id:.4f}, psi_ood={psi_ood:.4f}",
    )

    clean_auc = float(payload.get("clean_auc", 0.0))
    clean_fb = bool(payload.get("clean_fallback", True))
    drift_fb = bool(payload.get("drift_fallback", False))
    drift_valid = bool(payload.get("drift_probs_valid", False))
    drift_review = float(payload.get("drift_review_rate", 0.0))
    fallback_ok = (
        not clean_fb
        and clean_auc >= 0.75
        and drift_fb
        and drift_valid
        and drift_review >= 0.50
    )
    add(
        "drift-fallback",
        "Drifted batch triggers conservative fallback & clipping",
        fallback_ok,
        f"clean_auc={clean_auc:.3f}, clean_fb={clean_fb}, drift_fb={drift_fb}, review_rate={drift_review:.2f}",
    )

    # Constraint Shift #3: Streaming Transform Cap (state <= 64 & latency <= 2.5x ref)
    max_enc_state = int(payload.get("max_enc_state", 9999))
    max_pipe_state = int(payload.get("max_pipe_state", 9999))
    user_ms = float(payload.get("elapsed_ms", 0.0))
    latency_ratio = (user_ms / max(1.0, float(ref_elapsed_ms))) if ref_elapsed_ms is not None else 1.0
    shift_ok = (
        max_enc_state <= 64
        and max_pipe_state <= 64
        and latency_ratio <= 2.5
    )
    add(
        "constraint-shift-streaming",
        "[Constraint Shift] Bounded transform state <= 64 & latency <= 2.5x ref",
        shift_ok,
        f"enc_state={max_enc_state}/64, pipe_state={max_pipe_state}/64, latency_ratio={latency_ratio:.2f}x",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100.0 * sum(1 for c in checks if c["passed"]) / len(checks)),
        "summary": f"{sum(1 for c in checks if c['passed'])}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "psi_ood": round(psi_ood, 4) if math.isfinite(psi_ood) else -1.0,
            "clean_auc": round(clean_auc, 3),
            "max_enc_state": max_enc_state,
            "max_pipe_state": max_pipe_state,
            "latency_ratio": round(latency_ratio, 2),
        },
    }
