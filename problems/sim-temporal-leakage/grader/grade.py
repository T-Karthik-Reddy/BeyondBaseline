def grade(payload: dict, seed: int = 101) -> dict:
    _ = seed
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    chrono_ok = bool(payload.get("chronological_ok")) and payload.get("train_rows", 0) > 0 and payload.get("test_rows", 0) > 0
    add("chronological-split", "Strict chronological train/test split", chrono_ok, f"train={payload.get('train_rows')}, test={payload.get('test_rows')}")

    leak_diff = float(payload.get("future_leak_diff", float("inf")))
    causal_ok = bool(payload.get("finite_ok")) and leak_diff < 1e-9
    add("causal-features", "Zero future leakage in rolling & lag features", causal_ok, f"max future-perturbation diff={leak_diff:.2e}")

    auc = float(payload.get("val_roc_auc", 0.0))
    auc_ok = auc >= 0.78
    add("causal-auc", "Chronological test ROC-AUC >= 0.78", auc_ok, f"ROC-AUC={auc:.3f}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} patch checks passed",
        "checks": checks,
        "metrics": {
            "val_roc_auc": auc,
            "val_acc": float(payload.get("val_acc", 0.0)),
            "future_leak_diff": leak_diff,
        },
    }
