import json
import solution


def run_extract(seed: int = 505):
    docs = [
        ["bm25", "lexical", "search", "ranking"],
        ["dense", "embedding", "vector", "search"],
        ["bm25", "bm25", "hybrid", "search", "fusion"],
        [],
        ["unrelated", "garden", "flowers"],
    ]
    bm = solution.bm25_scores(docs, ["bm25", "hybrid"])
    fused = solution.reciprocal_rank_fusion([[2, 0, 1], [1, 2, 3], [2, 3, 0]], k=60)
    tie_fused = solution.reciprocal_rank_fusion([[10, 5], [5, 10]], k=60)
    return {
        "bm25": [float(v) for v in bm],
        "fused": [int(x) for x in fused],
        "tie_fused": [int(x) for x in tie_fused],
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
