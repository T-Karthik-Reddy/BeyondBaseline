import math

import numpy as np

from data import load_predictions


def paired_bootstrap(y, pred_a, pred_b, n_boot, rng):
    # TODO: return (gain, low, high)
    return 0.0, 0.0, 0.0


def mcnemar_p(y, pred_a, pred_b):
    # TODO: exact two-sided p-value
    return 1.0


def holm(p_values):
    # TODO: adjust for the number of comparisons
    return list(p_values)


def compare_to_baseline(y, baseline, candidates, rng, alpha=0.05, min_gain=0.01):
    # TODO: fill in gain, low, high, p and verdict, then decide
    rows = [
        {"model": name, "accuracy": float(np.mean(pred == y)), "gain": 0.0, "low": 0.0, "high": 0.0, "p": 1.0, "verdict": "unclear"}
        for name, pred in candidates.items()
    ]
    return {"rows": rows, "choice": max(rows, key=lambda r: r["accuracy"])["model"]}


if __name__ == "__main__":
    y, baseline, candidates = load_predictions()
    result = compare_to_baseline(y, baseline, candidates, np.random.default_rng(0))
    print(f"production accuracy {np.mean(baseline == y):.3f}")
    for r in result["rows"]:
        print(f"{r['model']:10} {r['accuracy']:.3f}  gain {r['gain']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  p={r['p']:.4f}  {r['verdict']}")
    print("choice:", result["choice"])
