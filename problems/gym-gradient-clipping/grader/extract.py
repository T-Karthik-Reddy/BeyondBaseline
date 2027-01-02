import json
import numpy as np
import solution


def _grads(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0.0, s, size=shape) for s, shape in ((3.0, (4, 5)), (0.1, (7,)), (1.0, (2, 3, 2)))]


def _run(grads, max_norm):
    before = [g.copy() for g in grads]
    clipped, total = solution.clip_grad_norm(grads, max_norm)
    return {
        "clipped": [np.asarray(g, dtype=np.float64).tolist() for g in clipped],
        "total": float(total),
        "inputs_kept": all(np.array_equal(a, b) for a, b in zip(before, grads)),
    }


def run_extract(seed: int = 604):
    return {
        "over": _run(_grads(seed), 2.0),
        "under": _run(_grads(seed), 1000.0),
        "zero": _run([np.zeros(3), np.zeros((2, 2))], 1.0),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
