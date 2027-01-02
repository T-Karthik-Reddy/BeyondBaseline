def grade(payload: dict, seed: int = 911) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    happy = payload.get("happy") or {}
    add(
        "happy-slices",
        "Chunk slices match original document offsets",
        happy.get("ok") and happy.get("valid_slices") and happy.get("strictly_increasing"),
        f"ok={happy.get('ok')}, valid_slices={happy.get('valid_slices')}, inc={happy.get('strictly_increasing')}",
    )

    eq = payload.get("overlap_eq") or {}
    gt = payload.get("overlap_gt") or {}
    add(
        "stride-guard",
        "overlap >= chunk_size still makes positive forward progress",
        eq.get("ok") and eq.get("strictly_increasing") and eq.get("last_end") == 16
        and gt.get("ok") and gt.get("strictly_increasing") and gt.get("last_end") == 16,
        f"eq={eq}, gt={gt}",
    )

    add(
        "tail-chunk",
        "Trailing partial chunk is preserved up to len(doc)",
        bool(payload.get("tail_covered")) and bool(payload.get("tail_has_marker")),
        f"tail_covered={payload.get('tail_covered')}, tail_has_marker={payload.get('tail_has_marker')}",
    )

    add(
        "citation-offsets",
        "Citation offsets align with original document despite leading whitespace",
        bool(payload.get("pipeline_cit_ok"))
        and payload.get("ws_cit_quote") == "TARGET_SPAN"
        and payload.get("ws_cit_slice") == "TARGET_SPAN",
        f"pipeline_cit_ok={payload.get('pipeline_cit_ok')}, ws_quote={payload.get('ws_cit_quote')!r}",
    )

    empty = payload.get("empty") or {}
    add(
        "empty-doc",
        "Empty document returns zero chunks cleanly",
        empty.get("ok") and empty.get("count") == 0,
        f"empty={empty}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"num_chunks": happy.get("count") or 0},
    }
