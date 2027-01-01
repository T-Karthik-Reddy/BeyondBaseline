import json
import numpy as np
import solution


def run_extract(seed: int = 505):
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.8, 0.15, 0.05])
    m = solution.info_metrics(p, q)
    same = solution.info_metrics(p, p)
    return {"m": m, "same": same}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
