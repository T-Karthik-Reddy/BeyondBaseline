def grade(payload: dict, seed: int = 908) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    ct = payload.get("case_train")
    cs = payload.get("case_serve")
    add(
        "train-serve-case",
        "Training and serving normalize text casing identically",
        ct == [1, 2, 7] and cs == [1, 2, 7],
        f"train={ct}, serve={cs}",
    )

    unk = payload.get("unk_seq")
    add(
        "unk-preserved",
        "Unknown tokens map to <UNK> (0) instead of being dropped",
        unk == [1, 0, 7, 8],
        f"unk_seq={unk}",
    )

    max_len = int(payload.get("max_len", 4))
    expected_long = [1, 2, 3, 4, 5][:max_len]
    long_seq = payload.get("long_seq")
    zero_len = payload.get("zero_len")
    add(
        "right-truncation",
        "Long sequences truncate on the right, keeping the prompt header",
        long_seq == expected_long and zero_len == [],
        f"long_seq={long_seq}, expected={expected_long}, zero_len={zero_len}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"unk_len": len(unk or [])},
    }
