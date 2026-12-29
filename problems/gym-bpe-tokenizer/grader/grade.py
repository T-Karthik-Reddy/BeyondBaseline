from collections import Counter


def _ref_merge(ids, pair, new_id):
    out, i, n = [], 0, len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _ref_train(ids, k):
    seq = list(ids)
    merges = []
    for i in range(k):
        if len(seq) < 2:
            break
        c = Counter(zip(seq, seq[1:]))
        bp = min(c.keys(), key=lambda p: (-c[p], p))
        seq = _ref_merge(seq, bp, 256 + i)
        merges.append((bp, 256 + i))
    return merges


def grade(payload: dict, seed: int = 503) -> dict:
    corpus = "aaabdaaabac aaabdaaabac low lower newest widest low lower"
    exp_merges = [[[a, b], nid] for (a, b), nid in _ref_train(list(corpus.encode("utf-8")), 8)]
    checks = []

    def add(cid, name, ok, message):
        checks.append({"id": cid, "name": name, "passed": bool(ok), "message": message})

    add("merges", "Learned 8 deterministic BPE merges", payload["merges"] == exp_merges, f"{len(payload['merges'])} merges matched")

    compressed = len(payload["enc"]) < payload["raw_len"]
    add("compression", "Encoding compresses sequence length", compressed, f"{payload['raw_len']} -> {len(payload['enc'])} tokens")

    roundtrip = payload["dec"] == "aaabdaaabac low"
    add("roundtrip", "Decode(encode(text)) exact round-trip", roundtrip, repr(payload["dec"]))

    triple_ok = payload["triple_enc"] == [256, 97]
    add("non-overlap", "Non-overlapping left-to-right merge on 'aaa'", triple_ok, f"got {payload['triple_enc']}")

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "passed": passed_count == len(checks),
        "score": round(100.0 * passed_count / len(checks)),
        "summary": f"{passed_count}/{len(checks)} checks passed",
        "checks": checks,
        "metrics": {"checks_passed": passed_count},
    }
