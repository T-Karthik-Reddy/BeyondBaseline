def grade(payload: dict, seed: int = 506) -> dict:
    s = float(payload["psi_same"])
    c = float(payload["psi_clean"])
    d = float(payload["psi_drift"])
    checks = [
        {"id": "same", "name": "Identical distribution yields PSI ~ 0", "passed": abs(s) < 1e-6, "message": f"psi_same={s:.6f}"},
        {"id": "clean", "name": "Unshifted sample yields PSI < 0.08", "passed": 0.0 <= c < 0.08, "message": f"psi_clean={c:.4f}"},
        {"id": "drift", "name": "1.2σ shifted sample yields PSI > 0.25", "passed": d > 0.25, "message": f"psi_drift={d:.4f}"},
    ]
    passed = sum(ch["passed"] for ch in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"psi_drift": d}}
