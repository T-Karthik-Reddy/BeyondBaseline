def grade(payload: dict, seed: int = 902) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "cache-bounded",
        "KVCache stays bounded at max_len and keeps the most recent tokens",
        payload.get("cache_bounded") and payload.get("cache_keeps_recent") and payload.get("long_bounded"),
        f"bounded={payload.get('cache_bounded')}, recent={payload.get('cache_keeps_recent')}, long_len={payload.get('long_cache_len')}/{payload.get('max_len')}",
    )

    add(
        "position-offset",
        "Cached decoding applies exact start_pos offset matching full prefill",
        payload.get("pos_changes") and payload.get("step_matches_prefill"),
        f"pos_changes={payload.get('pos_changes')}, step_matches_prefill={payload.get('step_matches_prefill')}",
    )

    diff = float(payload.get("logits_diff", 1.0))
    add(
        "request-isolation",
        "RequestDecoder clears the KV cache between separate requests",
        diff < 1e-9 and payload.get("isolated_len"),
        f"max |logit diff|={diff:.2e}, isolated_len={payload.get('isolated_len')}",
    )

    burst_max_len = int(payload.get("burst_max_len", 8))
    burst_max_active = int(payload.get("burst_max_active", 999))
    burst_diff = float(payload.get("burst_logits_diff", 1.0))
    shift_ok = (
        burst_max_active <= burst_max_len
        and bool(payload.get("burst_cache_bounded"))
        and bool(payload.get("burst_cache_tail_ok"))
        and bool(payload.get("burst_len_isolated"))
        and burst_diff < 1e-9
    )
    add(
        "constraint-shift-session-burst",
        f"[Constraint Shift] Bounded KV cache <= {burst_max_len} & zero bleed across 24-session burst",
        shift_ok,
        f"peak_len={burst_max_active}/{burst_max_len}, cache_ok={payload.get('burst_cache_bounded')}, tail_ok={payload.get('burst_cache_tail_ok')}, logit_diff={burst_diff:.2e}",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {
            "cross_request_logit_diff": diff,
            "long_cache_len": payload.get("long_cache_len"),
            "burst_peak_cache_len": burst_max_active,
            "burst_logit_diff": burst_diff,
        },
    }
