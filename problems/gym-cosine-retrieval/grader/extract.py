import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    # Very different lengths, so ranking by dot product or distance gives a different order.
    docs = rng.normal(size=(40, 8)) * rng.uniform(0.05, 20.0, size=(40, 1))
    queries = rng.normal(size=(12, 8)) * rng.uniform(0.05, 20.0, size=(12, 1))
    docs[5] = 0.0
    return docs, queries


def run_extract(seed: int = 504):
    docs, queries = _data(seed)
    zero_query = np.vstack([np.zeros(8), queries[0]])
    return {
        "top1": np.asarray(solution.retrieve_topk(queries, docs, k=1)).tolist(),
        "top5": np.asarray(solution.retrieve_topk(queries, docs, k=5)).tolist(),
        "all": np.asarray(solution.retrieve_topk(queries, docs, k=40)).tolist(),
        "zero_query": np.asarray(solution.retrieve_topk(zero_query, docs, k=5)).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
