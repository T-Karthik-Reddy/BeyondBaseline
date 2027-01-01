import json, solution


def run_extract(seed: int = 603):
    bm25 = ["d2", "d1", "d4"]
    dense = ["d1", "d3", "d2"]
    return {"fused": solution.rrf_fuse([bm25, dense], k=10)}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
