import math

import numpy as np

from data import load_predictions


def _difference(y, pred_a, pred_b):
    """Per row: 1 if only B is right, -1 if only A is right, 0 if they tie."""
    return (pred_b == y).astype(np.int64) - (pred_a == y).astype(np.int64)


def paired_bootstrap(y, pred_a, pred_b, n_boot, rng):
    diff = _difference(y, pred_a, pred_b)
    n = len(diff)
    gains = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def mcnemar_p(y, pred_a, pred_b):
    diff = _difference(y, pred_a, pred_b)
    only_a, only_b = int((diff < 0).sum()), int((diff > 0).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    adjusted, highest = np.zeros(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        highest = max(highest, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = highest
    return adjusted.tolist()


def compare_to_baseline(y, baseline, candidates, rng, alpha=0.05, min_gain=0.01):
    adjusted = holm([mcnemar_p(y, baseline, pred) for pred in candidates.values()])
    rows = []
    for (name, pred), p in zip(candidates.items(), adjusted):
        gain, low, high = paired_bootstrap(y, baseline, pred, 2000, rng)
        verdict = "unclear" if p >= alpha else "better" if gain > 0 else "worse"
        rows.append({"model": name, "accuracy": float(np.mean(pred == y)), "gain": gain, "low": low, "high": high, "p": p, "verdict": verdict})
    good = [r for r in rows if r["verdict"] == "better" and r["gain"] >= min_gain]
    return {"rows": rows, "choice": max(good, key=lambda r: r["gain"])["model"] if good else "baseline"}


if __name__ == "__main__":
    y, baseline, candidates = load_predictions()
    result = compare_to_baseline(y, baseline, candidates, np.random.default_rng(0))
    print(f"production accuracy {np.mean(baseline == y):.3f}")
    for r in result["rows"]:
        print(f"{r['model']:10} {r['accuracy']:.3f}  gain {r['gain']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  p={r['p']:.4f}  {r['verdict']}")
    print("choice:", result["choice"])
