import json, numpy as np, solution


def run_extract(seed: int = 604):
    grads = [np.array([3.0, 4.0]), np.array([0.0, 12.0])]
    clipped, total = solution.clip_grad_norm(grads, max_norm=6.5)
    after = float(np.sqrt(sum(float(np.sum(g * g)) for g in clipped)))
    unchanged, _ = solution.clip_grad_norm(grads, max_norm=100.0)
    return {"total": float(total), "after": after, "ratio_preserved": float(clipped[0][0] / clipped[0][1]), "unchanged_0": unchanged[0].tolist()}


if __name__ == "__main__":
    print(json.dumps(run_extract()))
