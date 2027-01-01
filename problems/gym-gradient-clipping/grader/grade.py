def grade(payload: dict, seed: int = 604) -> dict:
    checks = [
        {"id": "norm", "name": "Global norm equals 13.0", "passed": abs(float(payload["total"]) - 13.0) < 1e-5, "message": f"total={payload['total']:.4f}"},
        {"id": "clip", "name": "Clipped global norm <= 6.5", "passed": abs(float(payload["after"]) - 6.5) < 1e-4, "message": f"after={payload['after']:.4f}"},
        {"id": "dir", "name": "Gradient direction preserved (3/4 = 0.75)", "passed": abs(float(payload["ratio_preserved"]) - 0.75) < 1e-5, "message": f"ratio={payload['ratio_preserved']:.4f}"},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"after_norm": float(payload["after"])}}
