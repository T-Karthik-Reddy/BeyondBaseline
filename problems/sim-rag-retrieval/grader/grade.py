import numpy as np


def grade(payload: dict, seed: int = 909) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    metas = payload.get("chunks_meta", [])
    meta_ok = len(metas) >= 3 and all(
        m.get("doc_id") and m.get("section") and m.get("version") is not None
        for m in metas
    )
    add("metadata-kept", "Chunking preserves doc_id/section/version", meta_ok, f"{len(metas)} chunks checked")

    top = payload.get("top_unfiltered") or {}
    score = float(top.get("score", -999.0))
    norm_ok = (
        top.get("metadata", {}).get("doc_id") == "sec-1"
        and np.isfinite(score)
        and -1.0001 <= score <= 1.0001
        and payload.get("zero_score_finite", False)
    )
    add("l2-normalized", "Cosine similarity via L2 normalization", norm_ok, f"top doc={top.get('metadata', {}).get('doc_id')}, score={score:.4f}")

    filt = payload.get("filtered_sections", [])
    filt_ok = len(filt) > 0 and all(s == "reliability" for s in filt)
    add("metadata-filter", "Section metadata filter returns matching chunks", filt_ok, f"sections={filt}")

    # Constraint shift check
    cache_len = int(payload.get("cache_len_after_burst", 999))
    shift_ok = cache_len <= 32 and bool(payload.get("hot_hit_ok")) and bool(payload.get("old_evicted"))
    add(
        "constraint-shift-cache",
        "[Constraint Shift] Bounded cache <= 32 with eviction",
        shift_ok,
        f"size={cache_len}/32, hot_hit={payload.get('hot_hit_ok')}, old_evicted={payload.get('old_evicted')}",
    )

    base_passed = all(c["passed"] for c in checks[:3])
    all_passed = all(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "base_passed": base_passed,
        "constraint_shift_triggered": base_passed,
        "score": round(100.0 * sum(1 for c in checks if c["passed"]) / len(checks)),
        "summary": f"{sum(1 for c in checks if c['passed'])}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"cache_size": cache_len, "top_score": score},
    }
