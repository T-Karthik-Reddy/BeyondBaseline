import json
import numpy as np
import solution


def _docs(seed):
    rng = np.random.default_rng(seed)
    words = ["model", "data", "loss", "train", "batch", "token", "layer", "graph", "query"]
    weights = np.array([9, 7, 5, 4, 3, 2, 2, 1, 1]) / 34
    return [[words[i] for i in rng.choice(9, size=n, p=weights)] for n in (4, 9, 15, 6, 11, 3)]


def run_extract(seed: int = 605):
    def run(docs):
        matrix, vocab = solution.compute_tfidf(docs)
        return {"matrix": np.asarray(matrix, dtype=np.float64).tolist(), "vocab": list(vocab)}

    return {
        "small": run([["cat", "sat"], ["cat", "dog"], ["dog", "ran", "ran"]]),
        "random": run(_docs(seed)),
        "empty_doc": run([["b", "a", "b"], [], ["a"]]),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
