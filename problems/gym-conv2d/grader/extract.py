import json
import numpy as np
import solution

CASES = {
    "basic": dict(x=(1, 1, 5, 5), w=(1, 1, 3, 3), stride=1, pad=0),
    "channels": dict(x=(2, 3, 6, 5), w=(4, 3, 3, 2), stride=1, pad=0),
    "padded": dict(x=(2, 2, 5, 5), w=(3, 2, 3, 3), stride=1, pad=1),
    "strided": dict(x=(2, 2, 6, 8), w=(2, 2, 3, 3), stride=2, pad=0),
    "mixed": dict(x=(2, 2, 7, 6), w=(3, 2, 3, 2), stride=3, pad=2),
}


def _arrays(seed, index, case):
    rng = np.random.default_rng([seed, index])
    x, w = rng.normal(size=case["x"]), rng.normal(size=case["w"])
    return x, w, rng.normal(size=case["w"][0]), rng


def run_extract(seed: int = 822):
    out = {}
    for index, (name, case) in enumerate(CASES.items()):
        x, w, b, rng = _arrays(seed, index, case)
        s, p = case["stride"], case["pad"]
        shape = [(case["x"][d] + 2 * p - case["w"][d]) // s + 1 for d in (2, 3)]
        grad = rng.normal(size=(case["x"][0], case["w"][0], *shape))
        y = solution.conv2d(x.copy(), w.copy(), b.copy(), stride=s, pad=p)
        dx, dw, db = solution.conv2d_backward(grad.copy(), x.copy(), w.copy(), stride=s, pad=p)
        out[name] = {k: np.asarray(v, dtype=np.float64).tolist() for k, v in dict(y=y, dx=dx, dw=dw, db=db).items()}
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
