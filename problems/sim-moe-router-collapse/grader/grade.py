def grade(payload: dict, seed: int = 903) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "aux-loss-active",
        "total_loss includes load-balancing aux loss and penalizes collapse",
        payload.get("aux_matches") and payload.get("aux_penalizes_collapse"),
        f"collapsed={payload.get('loss_collapsed'):.4f}, uniform={payload.get('loss_uniform'):.4f}",
    )

    add(
        "topk-renormalized",
        "Top-k gating weights are renormalized to sum to 1.0 per token",
        payload.get("topk_normalized") and payload.get("topk_shape_ok") and payload.get("topk_monotone"),
        f"max |sum-1|={payload.get('max_topk_sum_err', 1.0):.2e}",
    )

    add(
        "residual-preserved",
        "Dropped tokens preserve their residual input x",
        payload.get("dropped_count", 0) > 0 and payload.get("residual_preserved") and payload.get("active_changed"),
        f"dropped={payload.get('dropped_count')}, residual_preserved={payload.get('residual_preserved')}",
    )

    burst_dropped = int(payload.get("burst_dropped", 0))
    burst_aux_gap = float(payload.get("burst_aux_gap", 0.0))
    shift_ok = (
        burst_dropped >= 40
        and bool(payload.get("burst_residual_ok"))
        and bool(payload.get("burst_active_changed"))
        and bool(payload.get("burst_finite"))
        and bool(payload.get("burst_weights_ok"))
        and burst_aux_gap >= 0.2
    )
    add(
        "constraint-shift-skew-spike",
        "[Constraint Shift] Skewed 64-token spike keeps residual, weight norm & aux penalty",
        shift_ok,
        f"dropped={burst_dropped}, residual={payload.get('burst_residual_ok')}, weights_ok={payload.get('burst_weights_ok')}, aux_gap={burst_aux_gap:.3f}",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "max_topk_sum_err": payload.get("max_topk_sum_err"),
            "dropped_count": payload.get("dropped_count"),
            "burst_dropped": burst_dropped,
            "burst_aux_gap": round(burst_aux_gap, 4),
        },
    }
