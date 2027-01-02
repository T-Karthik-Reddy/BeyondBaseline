def grade(payload: dict, seed: int = 905) -> dict:
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add(
        "index-version-match",
        "build_index embeds with the supplied encoder and tags its version",
        payload.get("index_version_ok") and payload.get("index_vectors_ok") and payload.get("top_doc_ok"),
        f"version={payload.get('index_version')!r}, vectors_ok={payload.get('index_vectors_ok')}, top_doc_ok={payload.get('top_doc_ok')}",
    )

    add(
        "cosine-normalized",
        "score_documents uses L2-normalized cosine similarity",
        payload.get("cosine_ok"),
        f"scores={payload.get('scores')}",
    )

    add(
        "version-guard",
        "Retriever raises EmbeddingVersionMismatchError on version skew",
        payload.get("guard_raised"),
        f"guard_raised={payload.get('guard_raised')}",
    )

    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed == len(checks),
        "score": round(100 * passed / len(checks)),
        "summary": f"{passed}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"guard_raised": bool(payload.get("guard_raised")), "cosine_ok": bool(payload.get("cosine_ok"))},
    }
