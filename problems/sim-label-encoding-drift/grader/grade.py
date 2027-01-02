def grade(payload: dict, seed: int = 914) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "single-fit",
        "Encoder is fit once on train and reused on test without ID drift",
        payload.get("mapping") == {"alpha": 0, "beta": 1, "gamma": 2}
        and payload.get("test_ids") == [1, 2, -1],
        f"mapping={payload.get('mapping')}, test_ids={payload.get('test_ids')}",
    )

    add(
        "unknown-bucket",
        "Unseen categories map to unknown_id (-1), never valid class 0",
        payload.get("unk_val") == -1,
        f"unk_val={payload.get('unk_val')}",
    )

    row0_err = abs(float(payload.get("row0_oof", -999.0)) - float(payload.get("expected_row0", 999.0)))
    unseen_err = abs(float(payload.get("unseen_fallback", -999.0)))
    add(
        "no-target-leak",
        "Out-of-fold target encoder excludes validation fold rows",
        float(payload.get("fold0_diff", 1.0)) < 1e-9
        and row0_err < 1e-9
        and unseen_err < 1e-9,
        f"fold0_diff={payload.get('fold0_diff')}, row0_err={row0_err}, unseen_fallback={payload.get('unseen_fallback')}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"fold0_leak_diff": payload.get("fold0_diff", 0.0)},
    }
