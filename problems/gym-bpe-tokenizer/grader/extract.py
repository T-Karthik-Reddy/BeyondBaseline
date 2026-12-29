import json
import solution


def run_extract(seed: int = 503):
    corpus = "aaabdaaabac aaabdaaabac low lower newest widest low lower"
    raw_ids = list(corpus.encode("utf-8"))
    merges = solution.train_bpe(raw_ids, num_merges=8)
    enc = solution.encode("aaabdaaabac low", merges)
    dec = solution.decode(enc, merges)
    # Non-overlapping triple check
    triple_merges = solution.train_bpe(list(b"aaa"), num_merges=1)
    triple_enc = solution.encode("aaa", triple_merges)
    return {
        "merges": [[list(p), int(nid)] for p, nid in merges],
        "enc": [int(x) for x in enc],
        "dec": dec,
        "raw_len": len(list("aaabdaaabac low".encode("utf-8"))),
        "triple_enc": [int(x) for x in triple_enc],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
