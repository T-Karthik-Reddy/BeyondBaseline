def grade(payload: dict, seed: int = 906) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    rows = payload.get("rows") or []
    by_id = {r["entity_id"]: r for r in rows}
    default_val = float(payload.get("default_val", -5.0))

    u1 = by_id.get("u1")
    u2 = by_id.get("u2")
    add(
        "asof-past-only",
        "As-of lookup selects the latest timestamp <= event_ts",
        u1 is not None
        and abs(u1["asof_value"] - 30.0) < 1e-9
        and u2 is not None
        and abs(u2["asof_value"] - 15.0) < 1e-9,
        f"u1={u1}, u2={u2}",
    )

    add(
        "strict-prior-mean",
        "Prior mean aggregates strictly before cutoff_ts",
        u1 is not None
        and abs(u1["prior_mean"] - 15.0) < 1e-9
        and u2 is not None
        and abs(u2["prior_mean"] - 5.0) < 1e-9,
        f"u1_mean={u1.get('prior_mean') if u1 else None}, u2_mean={u2.get('prior_mean') if u2 else None}",
    )

    cold = by_id.get("cold")
    early = by_id.get("early")
    add(
        "left-join-defaults",
        "Unmatched and pre-history entities are kept with default_feature",
        len(rows) == 4
        and cold is not None
        and abs(cold["asof_value"] - default_val) < 1e-9
        and abs(cold["prior_mean"] - default_val) < 1e-9
        and early is not None
        and abs(early["asof_value"] - default_val) < 1e-9
        and abs(early["prior_mean"] - default_val) < 1e-9,
        f"row_count={len(rows)}, cold={cold}, early={early}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"row_count": len(rows)},
    }
