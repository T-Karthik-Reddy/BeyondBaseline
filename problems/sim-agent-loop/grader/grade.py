def grade(payload: dict, seed: int = 707) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    def got(case):
        return payload.get(case) or {}

    def ended(case, status, calls):
        r = got(case)
        return r.get("status") == status and r.get("calls") == calls

    budget = 3 + seed % 4
    happy = got("happy")
    add("happy-path", "Working tools still give an answer",
        ended("happy", "completed", 1) and happy.get("answer") == "30 days" and happy.get("steps") == 1,
        f"status={happy.get('status')}, answer={happy.get('answer')!r}")

    failing = got("always_failing")
    add("budget", "Every call uses one step, including failures",
        ended("always_failing", "step_limit", budget) and ended("always_working", "step_limit", budget)
        and failing.get("steps") == budget,
        f"{failing.get('calls')} calls with a budget of {budget}, status={failing.get('status')}")

    record = got("failure_record").get("last") or {}
    fallback = got("fallback")
    add("failure-visible", "Failures are reported so the policy can recover",
        record.get("ok") is False and record.get("value") is None and "timeout" in str(record.get("error"))
        and fallback.get("status") == "completed" and fallback.get("answer") == 1299,
        f"answer={fallback.get('answer')!r}, failed call ok={record.get('ok')}")

    empty = got("empty_value").get("last") or {}
    add("empty-value", "An empty value is still a success",
        empty.get("ok") is True and empty.get("value") == 0,
        f"ok={empty.get('ok')}, value={empty.get('value')!r}")

    stuck = got("stuck")
    add("loop-guard", "The same call stops after max_repeats, in any argument order",
        ended("stuck", "repeated_call", 3) and ended("stuck_failing", "repeated_call", 3)
        and ended("alternating", "repeated_call", 4),
        f"{stuck.get('calls')} calls with max_repeats=3, status={stuck.get('status')}")

    runs = payload.get("second_run")
    add("fresh-guard", "Each run starts with a clean guard", runs == ["completed"] * 3, f"three runs: {runs}")

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"calls_when_failing": failing.get("calls") or 0, "calls_when_stuck": stuck.get("calls") or 0},
    }
