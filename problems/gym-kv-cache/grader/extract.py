import json
import numpy as np
import solution


def run_extract(seed: int = 502):
    rng = np.random.default_rng(seed)
    T, D = 10, 8
    Q = rng.normal(0.0, 1.0, size=(T, D))
    K = rng.normal(0.0, 1.0, size=(T, D))
    V = rng.normal(0.0, 1.0, size=(T, D))

    full_out = solution.full_causal_attention(Q, K, V)
    cache = None
    step_outs = []
    cache_shapes = []
    for t in range(T):
        ot, cache = solution.cached_step(Q[t : t + 1], K[t : t + 1], V[t : t + 1], cache)
        step_outs.append(np.asarray(ot, dtype=np.float64)[0])
        cache_shapes.append(list(np.asarray(cache["k"]).shape))
    cached_out = np.vstack(step_outs)

    return {
        "full_out": np.asarray(full_out, dtype=np.float64).tolist(),
        "cached_out": cached_out.tolist(),
        "cache_shapes": cache_shapes,
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
