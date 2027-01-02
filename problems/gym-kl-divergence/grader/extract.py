import json
import numpy as np
import solution


def _data(seed):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(8), size=5), rng.dirichlet(np.ones(8) * 0.7, size=5)


def _run(p, q, **kwargs):
    m = solution.info_metrics(np.array(p, dtype=np.float64), np.array(q, dtype=np.float64), **kwargs)
    return [float(m[k]) for k in ("entropy", "cross_entropy", "kl")]


def run_extract(seed: int = 505):
    P, Q = _data(seed)
    return {
        "random": [_run(p, q) for p, q in zip(P, Q)],
        "same": _run(P[0], P[0]),
        "zero_p": _run([0.5, 0.5, 0.0], [0.8, 0.15, 0.05]),
        "zero_both": _run([0.3, 0.7, 0.0], [0.6, 0.4, 0.0]),
        "zero_q": _run([0.5, 0.3, 0.2], [0.5, 0.5, 0.0]),
        "zero_q_eps": _run([0.5, 0.3, 0.2], [0.5, 0.5, 0.0], eps=1e-9),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
