import json
import numpy as np
import solution


def run_extract(seed: int = 504):
    logits = np.array([3.0, 2.0, 1.0, 0.2, -1.0, -3.0], dtype=np.float64)
    return {
        "greedy": np.asarray(solution.filter_distribution(logits, temperature=0.0)).tolist(),
        "temp_high": np.asarray(solution.filter_distribution(logits, temperature=2.0)).tolist(),
        "top_k": np.asarray(solution.filter_distribution(logits, temperature=1.0, top_k=2)).tolist(),
        "top_p": np.asarray(solution.filter_distribution(logits, temperature=1.0, top_p=0.8)).tolist(),
        "tiny_p": np.asarray(solution.filter_distribution(np.array([10.0, 0.0, -5.0]), temperature=1.0, top_p=0.1)).tolist(),
        "both": np.asarray(solution.filter_distribution(logits, temperature=1.0, top_k=4, top_p=0.8)).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
