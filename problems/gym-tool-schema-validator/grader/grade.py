def grade(payload: dict, seed: int = 507) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def accepted(*cases):
        wrong = [c for c in cases if payload.get(c) != {"ok": True, "errors": 0}]
        return not wrong, f"wrongly rejected: {wrong}" if wrong else "all accepted"

    def rejected(*cases):
        wrong = [c for c in cases if (payload.get(c) or {}).get("ok") is not False or payload[c]["errors"] < 1]
        return not wrong, f"not rejected with an error message: {wrong}" if wrong else "all rejected"

    add("valid", "Valid calls are accepted with no errors", *accepted("valid", "optional_left_out", "other_valid"))
    add("limits", "min and max themselves are allowed", *accepted("at_min", "at_max"))
    add("missing", "Missing required keys", *rejected("missing", "nothing", "other_missing"))
    add("extra", "Unknown keys", *rejected("extra"))
    add("bool", "True is not an int", *rejected("bool_as_int"))
    add("types", "Other wrong types", *rejected("text_as_int", "float_as_int", "int_as_text", "none_as_text"))
    add("range", "Values outside min and max", *rejected("below_min", "above_max", "other_below_min"))
    add("enum", "Values not in the enum", *rejected("bad_enum", "other_bad_enum"))
    count = (payload.get("three_problems") or {}).get("errors")
    add("all", "Every problem is reported, not only the first", count == 3, f"{count} errors for a call with 3 problems")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
