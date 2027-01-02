def grade(payload: dict, seed: int = 606) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def returned(case, delays):
        got = payload.get(case) or {}
        have = got.get("delays")
        return (
            got.get("result") == "ok"
            and got.get("calls") == len(delays) + 1
            and isinstance(have, list)
            and len(have) == len(delays)
            and all(abs(a - b) < 1e-9 for a, b in zip(have, delays))
        )

    def raised(case, error, calls):
        return payload.get(case) == {"raised": error, "calls": calls}

    add("first", "A call that works first time has no delays", returned("first_try", []), str(payload.get("first_try")))
    add("backoff", "Delays double for both retryable errors", returned("mixed", [0.25, 0.5, 1.0]) and returned("defaults", [0.5, 1.0, 2.0]), str(payload.get("mixed")))
    add("cap", "Delays stop growing at max_delay", returned("capped", [0.5, 1.0, 1.5, 1.5]), str(payload.get("capped")))
    add("failfast", "Other errors are raised after one call", raised("value_error", "ValueError", 1) and raised("os_error", "FileNotFoundError", 1), f"{payload.get('value_error')}, {payload.get('os_error')}")
    add("late", "Another error during a retry is raised at once", raised("late_value_error", "ValueError", 2), str(payload.get("late_value_error")))
    add("exhausted", "The last error is raised after max_retries retries", raised("exhausted", "TimeoutError", 3) and raised("no_retries", "ConnectionError", 1), f"{payload.get('exhausted')}, {payload.get('no_retries')}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed, "checks_total": len(checks)},
    }
