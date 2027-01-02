import math

import numpy as np


def paired_bootstrap(y, pred_a, pred_b, n_boot, rng):
    """Only three kinds of row exist, so draw how often each kind appears."""
    a, b, n = pred_a == y, pred_b == y, len(y)
    wins, losses = int(np.sum(b & ~a)), int(np.sum(a & ~b))
    counts = rng.multinomial(n, [wins / n, losses / n, 1 - wins / n - losses / n], size=n_boot)
    gains = np.sort((counts[:, 0] - counts[:, 1]) / n)
    return (wins - losses) / n, float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))


def mcnemar_p(y, pred_a, pred_b):
    a, b = pred_a == y, pred_b == y
    wins, losses = int(np.sum(b & ~a)), int(np.sum(a & ~b))
    n, small = wins + losses, min(wins, losses)
    logs = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2) for k in range(small + 1)]
    top = max(logs)
    return min(1.0, 2 * math.exp(top) * sum(math.exp(v - top) for v in logs))


def holm(p_values):
    m = len(p_values)
    ordered = sorted(range(m), key=lambda i: p_values[i])
    out = [0.0] * m
    for rank, i in enumerate(ordered):
        out[i] = min(1.0, max((m - r) * p_values[j] for r, j in enumerate(ordered[: rank + 1])))
    return out


def compare_to_baseline(y, baseline, candidates, rng, alpha=0.05, min_gain=0.01):
    names = list(candidates)
    p = dict(zip(names, holm([mcnemar_p(y, baseline, candidates[n]) for n in names])))
    rows, choice, top = [], "baseline", -1.0
    for name in names:
        gain, low, high = paired_bootstrap(y, baseline, candidates[name], 2000, rng)
        verdict = "unclear"
        if p[name] < alpha:
            verdict = "better" if gain > 0 else "worse"
        if verdict == "better" and gain >= min_gain and gain > top:
            choice, top = name, gain
        rows.append(dict(model=name, accuracy=float((candidates[name] == y).mean()), gain=gain, low=low, high=high, p=p[name], verdict=verdict))
    return {"rows": rows, "choice": choice}
