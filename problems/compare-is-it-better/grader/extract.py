import json

import numpy as np

import significance as user
from data import load_predictions

P_VALUES = [
    [0.01, 0.04, 0.03, 0.005],
    [0.02, 0.02, 0.02],
    [0.9, 0.4, 0.0001, 0.3, 0.012],
    [0.03],
]
# Rows only the candidate gets right, and rows only the baseline gets right.
SPLITS = {"even": (40, 40), "close": (30, 24), "clear": (70, 30), "reversed": (30, 70), "one_sided": (9, 0), "same": (0, 0)}
SCENARIOS = {
    "main": None,
    "only_luck": {"a": (52, 33), "b": (40, 35), "c": (20, 24), "d": (33, 30)},
    "too_small": {"a": (14, 0), "b": (20, 18)},
    "two_good": {"a": (80, 30), "b": (95, 30), "c": (30, 90)},
}


def _pair(seed, wins, losses, size=1500):
    y, baseline, made = load_predictions(seed, {"x": (wins, losses)})
    return y[:size], baseline[:size], made["x"][:size]


def _large():
    """4,200 rows where the models disagree, so 2.0 ** n would overflow."""
    y = np.ones(9000, dtype=np.int64)
    a, b = y.copy(), y.copy()
    a[:2180] = 0
    b[2180:4200] = 0
    return y, a, b


def _boot(args, n_boot, seed):
    return [float(v) for v in user.paired_bootstrap(*args, n_boot, np.random.default_rng(seed))]


def run_extract(seed: int = 733):
    out = {
        "boot": _boot(_pair(seed, 92, 44), 3000, 1),
        # Few resamples, so runs that ignore rng would almost surely differ.
        "boot_repeat": [[_boot(_pair(seed, 92, 44), 40, s) for s in range(5)] for _ in range(2)],
        "boot_negative": _boot(_pair(seed + 1, 15, 60), 3000, 2),
        "boot_same": _boot(_pair(seed, 0, 0), 200, 3),
        "mcnemar": {name: float(user.mcnemar_p(*_pair(seed, *split))) for name, split in SPLITS.items()},
        "mcnemar_large": float(user.mcnemar_p(*_large())),
        "holm": [[float(v) for v in user.holm(list(p))] for p in P_VALUES],
        "scenarios": {},
    }
    for i, (name, changes) in enumerate(SCENARIOS.items()):
        y, baseline, candidates = load_predictions(seed) if changes is None else load_predictions(seed + i, changes)
        res = user.compare_to_baseline(y, baseline, candidates, np.random.default_rng(seed))
        out["scenarios"][name] = {
            "choice": str(res["choice"]),
            "rows": [
                {"model": str(r["model"]), "verdict": str(r["verdict"]), **{k: float(r[k]) for k in ("accuracy", "gain", "low", "high", "p")}}
                for r in res["rows"]
            ],
        }
    y, baseline, candidates = load_predictions(seed)
    strict = user.compare_to_baseline(y, baseline, candidates, np.random.default_rng(seed), alpha=0.9, min_gain=0.05)
    out["strict"] = {"choice": str(strict["choice"]), "verdicts": [str(r["verdict"]) for r in strict["rows"]]}
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
