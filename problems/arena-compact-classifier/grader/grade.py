import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _hidden_y_test(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_train, n_test, d = 1600, 600, 8
    X = rng.normal(0.0, 1.0, size=(n_train + n_test, d))
    score = (
        1.4 * X[:, 0] * X[:, 1]
        + 1.1 * (X[:, 2] ** 2 - 1.0)
        - 1.2 * X[:, 3]
        + 0.9 * X[:, 4]
        - 0.6 * X[:, 5] ** 2
        - 1.9
        + rng.normal(0.0, 0.35, size=(n_train + n_test,))
    )
    y = (score > 0.0).astype(np.int64)
    return y[n_train:]


def _measure_artifact_bytes(obj) -> int:
    """Estimate compact binary size (float32 per numeric leaf + small metadata overhead)."""
    if obj is None:
        return 0
    if isinstance(obj, bool):
        return 1
    if isinstance(obj, (int, float)):
        return 4
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, (list, tuple)):
        return 8 + sum(_measure_artifact_bytes(v) for v in obj)
    if isinstance(obj, dict):
        return 16 + sum(len(str(k)) + _measure_artifact_bytes(v) for k, v in obj.items())
    return 9999999


def grade(payload: dict, seed: int = 2026, ref_elapsed_ms: float | None = None) -> dict:
    y_true = _hidden_y_test(seed)
    preds = np.asarray(payload.get("preds", []), dtype=np.int64)
    if preds.shape != y_true.shape:
        return {
            "passed": False,
            "score": 0,
            "summary": f"Shape mismatch: got {preds.shape}, expected {y_true.shape}",
            "checks": [{"id": "shape", "name": "Prediction shape", "passed": False, "message": "Wrong prediction length"}],
            "metrics": {"f1": 0.0, "recall": 0.0, "precision": 0.0, "accuracy": 0.0, "model_size_kb": 9999.0, "latency_ratio": 99.0, "pareto_score": 0.0, "tier": "below-pass"},
        }

    f1 = float(f1_score(y_true, preds, zero_division=0))
    acc = float(accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    artifact = payload.get("artifact")
    measured_bytes = _measure_artifact_bytes(artifact) if isinstance(artifact, dict) and len(artifact) > 0 else 0
    raw_bytes = payload.get("model_bytes", 0)
    reported_ok = isinstance(raw_bytes, (int, float)) and not isinstance(raw_bytes, bool) and np.isfinite(raw_bytes)
    effective_bytes = max(measured_bytes, int(raw_bytes) if reported_ok else 0)
    valid_bytes = (measured_bytes >= 64) or (reported_ok and int(raw_bytes) >= 64 and artifact is None)
    # Require a non-empty plain artifact dict when reported size is suspiciously small
    if reported_ok and int(raw_bytes) < 64 and measured_bytes < 64:
        valid_bytes = False
    model_kb = max(0.06, float(effective_bytes) / 1024.0) if valid_bytes else 9999.0
    elapsed_ms = float(payload.get("elapsed_ms", 100.0))
    has_ref = ref_elapsed_ms is not None and float(ref_elapsed_ms) > 0
    base_ms = max(1.0, float(ref_elapsed_ms)) if has_ref else max(1.0, elapsed_ms)
    latency_ratio = (elapsed_ms / base_ms) if has_ref else 99.0

    # Composite multi-objective Pareto score (0 - 100)
    f1_part = np.clip((f1 - 0.5) / 0.45, 0.0, 1.0) * 55.0
    rec_part = np.clip((rec - 0.5) / 0.45, 0.0, 1.0) * 20.0
    size_part = np.clip(1.0 - (np.log10(max(model_kb, 1.0)) / np.log10(500.0)), 0.0, 1.0) * 15.0
    lat_part = np.clip(1.0 - max(0.0, latency_ratio - 0.8) / 3.0, 0.0, 1.0) * 10.0
    pareto_score = float(round(f1_part + rec_part + size_part + lat_part, 1))

    checks = [
        {"id": "f1", "name": "F1 score >= 0.81 (Gold >= 0.86)", "passed": f1 >= 0.81, "message": f"F1={f1:.3f}"},
        {"id": "recall", "name": "Recall >= 0.78 (Gold >= 0.84)", "passed": rec >= 0.78, "message": f"Recall={rec:.3f}"},
        {"id": "size", "name": "Model size <= 250 KB & >= 64 B (measured from artifact)", "passed": bool(valid_bytes and model_kb <= 250.0), "message": f"{model_kb:.1f} KB" if valid_bytes else f"Invalid artifact/model_bytes (measured={measured_bytes} B, reported={raw_bytes})"},
        {"id": "latency", "name": "Latency ratio <= 4.0x ref (Gold <= 1.5x)", "passed": bool(has_ref and latency_ratio <= 4.0), "message": f"{latency_ratio:.2f}x ref" if has_ref else "Missing reference timing"},
    ]
    all_pass = all(c["passed"] for c in checks)
    is_gold = all_pass and f1 >= 0.86 and rec >= 0.84 and model_kb <= 25.0 and latency_ratio <= 1.5
    tier = "gold" if is_gold else ("pass" if all_pass else "baseline")

    return {
        "passed": all_pass,
        "score": round(pareto_score),
        "summary": f"Tier: {tier.upper()} · F1={f1:.3f} · {model_kb:.1f} KB · Pareto {pareto_score}/100",
        "checks": checks,
        "metrics": {
            "f1": f1,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "model_size_kb": round(model_kb, 2),
            "elapsed_ms": round(elapsed_ms, 2),
            "latency_ratio": round(latency_ratio, 2),
            "pareto_score": pareto_score,
            "tier": tier,
        },
    }
