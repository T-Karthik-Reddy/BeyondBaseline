def grade(payload: dict, seed: int = 303) -> dict:
    _ = seed
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    max_diff = float(payload.get("max_rate_diff", 1.0))
    split_ok = max_diff <= 0.005
    add("stratified-split", "Stratified 3-way split preserves fraud ratio", split_ok, f"max split rate diff={max_diff:.4f}")

    hold_recall = float(payload.get("hold_recall", 0.0))
    hold_f1 = float(payload.get("hold_f1", 0.0))
    no_trap_ok = hold_recall >= 0.65 and hold_f1 >= 0.40
    add("no-accuracy-trap", "Avoids accuracy trap (recall >= 0.65, F1 >= 0.40)", no_trap_ok, f"recall={hold_recall:.3f}, F1={hold_f1:.3f}")

    val_sens = float(payload.get("threshold_val_sensitivity", 0.0))
    val_tune_ok = val_sens > 1e-3
    add("val-threshold-tuning", "Threshold tuned on validation split (not train)", val_tune_ok, f"val-shift threshold delta={val_sens:.4f}")

    # Constraint Shift #2: Alert Queue Cap
    alert_rate = float(payload.get("hold_alert_rate", 1.0))
    hold_precision = float(payload.get("hold_precision", 0.0))
    shift_ok = alert_rate <= 0.08 and hold_recall >= 0.72 and hold_precision >= 0.35
    add(
        "constraint-shift-alert-cap",
        "[Constraint Shift] Alert rate <= 0.08 with recall >= 0.72 & precision >= 0.35",
        shift_ok,
        f"alert_rate={alert_rate:.3f}, recall={hold_recall:.3f}, precision={hold_precision:.3f}",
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
            "hold_alert_rate": alert_rate,
            "hold_recall": hold_recall,
            "hold_precision": hold_precision,
            "hold_f1": hold_f1,
        },
    }
