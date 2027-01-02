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

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"cross_request_logit_diff": diff, "long_cache_len": payload.get("long_cache_len")},
    }
