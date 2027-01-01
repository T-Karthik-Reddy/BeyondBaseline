def grade(payload: dict, seed: int = 507) -> dict:
    checks = [
        {"id": "valid", "name": "Valid tool call accepted", "passed": payload["valid"] is True, "message": str(payload["valid"])},
        {"id": "missing", "name": "Missing required key rejected", "passed": payload["missing"] is False, "message": str(payload["missing"])},
        {"id": "extra", "name": "Unknown extra key rejected", "passed": payload["extra"] is False, "message": str(payload["extra"])},
        {"id": "bool_int", "name": "Boolean rejected for int field", "passed": payload["bool_int"] is False, "message": str(payload["bool_int"])},
        {"id": "oob", "name": "Out-of-bounds integer rejected", "passed": payload["oob"] is False, "message": str(payload["oob"])},
        {"id": "enum", "name": "Invalid enum value rejected", "passed": payload["bad_enum"] is False, "message": str(payload["bad_enum"])},
    ]
    passed = sum(c["passed"] for c in checks)
    return {"passed": passed == len(checks), "score": round(100 * passed / len(checks)), "summary": f"{passed}/{len(checks)} checks passed", "checks": checks, "metrics": {"checks_passed": passed}}
