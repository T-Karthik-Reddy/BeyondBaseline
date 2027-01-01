def grade(payload: dict, seed: int = 606) -> dict:
    checks = [
        {"id": "ok", "name": "Recovers after 3 transient timeouts", "passed": payload["res"] == "ok", "message": str(payload["res"])},
        {"id": "delays", "name": "Exponential backoff capped at max_delay=1.5", "passed": payload["delays"] == [0.5, 1.0, 1.5], "message": f"delays={payload['delays']}"},
        {"id": "failfast", "name": "Non-retryable ValueError fails fast", "passed": payload["bad_raised"] is True, "message": str(payload["bad_raised"])},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
