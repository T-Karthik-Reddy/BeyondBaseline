import json, solution


def run_extract(seed: int = 602):
    return {
        "perfect": float(solution.ndcg_at_k([3, 2, 1, 0], 4)),
        "partial": float(solution.ndcg_at_k([0, 3, 1, 2], 3)),
        "zero": float(solution.ndcg_at_k([0, 0, 0], 3)),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
