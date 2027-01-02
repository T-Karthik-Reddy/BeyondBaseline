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

    long_doc_len = int(payload.get("long_doc_len", 0))
    ln = payload.get("long_normal") or {}
    lho = payload.get("long_high_ov") or {}
    anchors_ok = int(payload.get("anchors_ok", 0))
    anchors_total = int(payload.get("anchors_total", 6))
    max_high_ov = (long_doc_len // 10) + 5
    shift_ok = (
        ln.get("ok")
        and ln.get("strictly_increasing")
        and ln.get("valid_slices")
        and ln.get("count", 999) <= 20
        and ln.get("last_end") == long_doc_len
        and "FINAL_CLAUSE_END" in str(ln.get("last_text", ""))
        and lho.get("ok")
        and lho.get("strictly_increasing")
        and lho.get("valid_slices")
        and lho.get("count", 9999) <= max_high_ov
        and lho.get("last_end") == long_doc_len
        and anchors_ok == anchors_total
    )
    add(
        "constraint-shift-long-doc",
        "[Constraint Shift] Multi-section doc keeps bounded chunks, tail & exact citations",
        shift_ok,
        f"normal={ln.get('count')}/20, high_ov={lho.get('count')}/{max_high_ov}, anchors={anchors_ok}/{anchors_total}",
    )

    base_passed = all(c["passed"] for c in checks[:5])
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
            "num_chunks": happy.get("count") or 0,
            "long_doc_chunks": ln.get("count") or 0,
            "anchors_cited": anchors_ok,
        },
    }
