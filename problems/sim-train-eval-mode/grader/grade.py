def grade(payload: dict, seed: int = 901) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "eval-mode-active",
        "evaluate() runs deterministically in eval mode without dropout",
        payload.get("eval_flag_ok") and payload.get("eval_deterministic") and payload.get("matches_eval_ref"),
        f"flag_ok={payload.get('eval_flag_ok')}, deterministic={payload.get('eval_deterministic')}, matches_ref={payload.get('matches_eval_ref')}",
    )

    mean_diff = float(payload.get("mean_diff", 1.0))
    var_diff = float(payload.get("var_diff", 1.0))
    add(
        "running-stats-frozen",
        "BatchNorm running stats stay frozen during evaluation",
        mean_diff < 1e-12 and var_diff < 1e-12,
        f"max |delta mean|={mean_diff:.2e}, max |delta var|={var_diff:.2e}",
    )

    add(
        "eval-reset-helper",
        "eval_mode() and validation cycle restore prior training flags",
        payload.get("inside_flag") is False
        and payload.get("inside_flag_eval") is False
        and payload.get("after_ctx_train")
        and payload.get("after_ctx_eval")
        and payload.get("after_cycle_train")
        and payload.get("after_eval_restored"),
        f"after_ctx_train={payload.get('after_ctx_train')}, after_ctx_eval={payload.get('after_ctx_eval')}, after_cycle_train={payload.get('after_cycle_train')}",
    )

    add(
        "train-updates-stats",
        "BatchNorm still updates running stats in training mode",
        bool(payload.get("train_updated_stats")),
        f"train_updated_stats={payload.get('train_updated_stats')}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"eval_mean_drift": mean_diff, "eval_var_drift": var_diff},
    }
