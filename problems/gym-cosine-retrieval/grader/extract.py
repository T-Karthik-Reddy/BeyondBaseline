import json
import numpy as np
import solution


def run_extract(seed: int = 504):
    rng = np.random.default_rng(seed)
    docs = rng.normal(0.0, 1.0, size=(20, 8))
    docs[5] = 0.0  # zero-norm edge case
    queries = np.vstack([docs[2] * 3.0, docs[11] * 0.2, docs[0]])
    idx = solution.retrieve_topk(queries, docs, k=3)
    return {"idx": np.asarray(idx).tolist()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
