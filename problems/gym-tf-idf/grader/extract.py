import json, numpy as np, solution


def run_extract(seed: int = 605):
    docs = [["cat", "sat"], ["cat", "dog"], ["dog", "ran", "ran"]]
    mat, vocab = solution.compute_tfidf(docs)
    return {"mat": np.asarray(mat).tolist(), "vocab": list(vocab)}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
