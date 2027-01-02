import json
import math

import ablation as user
import recipe

# Made-up models with known answers. Each part adds a fixed amount, some pairs cover for each other,
# and every seed shifts all scores together, so only paired differences give the right interval.
FAKES = {
    "mixed": {"parts": ["a", "b", "c", "d"], "base": 0.5, "worth": {"a": 0.1, "b": 0.03, "c": -0.04, "d": 0.002}, "shared": {"b+d": 0.06}, "wobble": 0.02, "seeds": [3, 4, 7, 11, 12, 20]},
    "two_pairs": {"parts": ["z", "y", "x", "w"], "base": 0.4, "worth": {"z": 0.0, "y": 0.0, "x": 0.0, "w": 0.0}, "shared": {"z+x": 0.15, "y+w": 0.12}, "wobble": 0.008, "seeds": [1, 2, 5, 8, 9]},
    "close_call": {"parts": ["p", "q", "r"], "base": 0.6, "worth": {"p": 0.05, "q": 0.008, "r": 0.011}, "shared": {"q+r": 0.05, "p+q": 0.024}, "wobble": 0.004, "seeds": [0, 1, 2, 3, 4, 5, 6, 7]},
    "one_for_two": {"parts": ["g", "h", "i"], "base": 0.5, "worth": {"g": -0.012, "h": 0.0, "i": 0.0}, "shared": {"g+h": 0.05, "g+i": 0.07}, "wobble": 0.002, "seeds": [1, 2, 3, 4, 5]},
    "nothing_helps": {"parts": ["m", "n"], "base": 0.7, "worth": {"m": -0.02, "n": 0.0}, "shared": {}, "wobble": 0.0, "seeds": [2, 3, 4]},
}


def fake_run(spec, parts, seed):
    kept = set(parts)
    score = spec["base"] + 0.09 * math.sin(7.3 * seed)
    score += sum(spec["worth"][p] for p in kept)
    score += sum(v * (1 + 0.5 * math.sin(5.1 * seed)) for pair, v in spec["shared"].items() if kept & set(pair.split("+")))
    for i, p in enumerate(spec["parts"]):
        if p in kept:
            score += spec["wobble"] * math.sin(12.9 * seed + 78.2 * (i + 1))
    return score


INTERVALS = [[0.1, 0.2, 0.15, 0.05], [-0.02, 0.01], [0.3, 0.3, 0.3], [float(i % 5) for i in range(12)]]


def _rows(rows):
    return [{"part": str(r["part"]), "verdict": str(r["verdict"]), **{k: float(r[k]) for k in ("cost", "low", "high")}} for r in rows]


def _study(run, parts, seeds):
    return {
        "rows": _rows(user.leave_one_out(run, list(parts), list(seeds))),
        "backups": [[str(a), str(b)] for a, b in user.backups(run, list(parts), list(seeds))],
        "smallest": [str(p) for p in user.smallest_version(run, list(parts), list(seeds))],
    }


def run_extract(seed: int = 0):
    out = {"intervals": [[float(v) for v in user.paired_interval(d)] for d in INTERVALS], "fakes": {}}
    for name, spec in FAKES.items():
        out["fakes"][name] = _study(lambda parts, s, spec=spec: fake_run(spec, parts, s), spec["parts"], spec["seeds"])

    spec = FAKES["two_pairs"]
    run = lambda parts, s: fake_run(spec, parts, s)
    out["strict_backups"] = [[str(a), str(b)] for a, b in user.backups(run, list(spec["parts"]), list(spec["seeds"]), min_extra=0.13)]
    out["loose_smallest"] = [str(p) for p in user.smallest_version(run, list(spec["parts"]), list(spec["seeds"]), max_cost=0.2)]

    # The real model. Scores are remembered, so a slow search is not punished twice.
    scores = {}

    def real(parts, s):
        key = (frozenset(parts), int(s))
        if key not in scores:
            scores[key] = recipe.run(parts, s)
        return scores[key]

    out["real"] = _study(real, recipe.PARTS, range(seed, seed + 10))
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
