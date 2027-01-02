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

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"max_topk_sum_err": payload.get("max_topk_sum_err"), "dropped_count": payload.get("dropped_count")},
    }
