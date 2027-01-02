import json

import numpy as np

import reproduce as user
from data import exact_ridge_error, load_data

TINY = [[0.0, 0.0, 0.0], [0.4, -0.3, 0.1], [1.0, 0.5, -1.0], [-1.2, 0.8, 0.6]]
SIZES, GAMMA, LAM = [32, 64, 128, 256, 512], 0.1, 0.3
RATES = [
    {"sizes": [10, 100, 1000], "means": [1.0, 0.1, 0.01]},
    {"sizes": [32, 64, 128, 256], "means": [0.3, 0.25, 0.11, 0.1]},
    {"sizes": [8, 512, 1024], "means": [0.5, 0.2, 0.7]},
]
# Made-up results: [kernel error and se] for each variant, then the model's errors and the exact error.
GOOD = [0.2, 0.1414, 0.1, 0.0707]
CLAIMS = {
    "all hold": [GOOD, GOOD, 0.01, [0.9, 0.7, 0.6, 0.52], 0.5],
    "phase too slow": [[0.2, 0.17, 0.15, 0.13], GOOD, 0.1, [0.9, 0.7, 0.6, 0.51], 0.5],
    "paired too fast": [GOOD, [0.2, 0.1, 0.05, 0.025], 0.1, [0.9, 0.7, 0.6, 0.51], 0.5],
    "model misses": [GOOD, GOOD, 0.01, [0.9, 0.5, 0.51, 0.53], 0.5],
    "model beats exact": [GOOD, GOOD, 0.01, [0.9, 0.7, 0.6, 0.45], 0.5],
    "one size differs": [GOOD, [0.2, 0.1414, 0.125, 0.0707], 0.008, [0.9, 0.7, 0.6, 0.6], 0.5],
    "within the noise": [GOOD, [0.225, 0.1414, 0.1, 0.0707], 0.01, [0.9, 0.7, 0.6, 0.5], 0.5],
    "paired is worse": [GOOD, [0.26, 0.184, 0.13, 0.092], 0.004, [0.9, 0.7, 0.6, 0.5], 0.5],
}


def claim_rows(means, se):
    return [{"n_features": 32 * 2**i, "mean": m, "se": se} for i, m in enumerate(means)]


def noisy_score(n_features, rng):
    return 3 / n_features**0.5 + 0.2 * rng.random()


def _features(X, n_features, gamma, seed, variant):
    return np.asarray(user.fourier_features(X, n_features, gamma, np.random.default_rng(seed), variant), dtype=np.float64)


def _rows(rows):
    return [{"n_features": int(r["n_features"]), "mean": float(r["mean"]), "se": float(r["se"])} for r in rows]


def run_extract(seed: int = 2007):
    X, y, X_test, y_test = load_data(seed)
    tiny = np.array(TINY)
    out = {"shapes": {}, "norms": {}, "largest": {}, "kernel": {}, "tiny_error": {}, "repeat": {}}
    for variant in ("phase", "paired"):
        Z = _features(X[:40], 24, 0.4, 1, variant)
        out["shapes"][variant] = list(Z.shape)
        out["norms"][variant] = (Z**2).sum(1).tolist()
        out["largest"][variant] = float(np.abs(Z).max())
        # Averaged over many draws, z(x) . z(y) must land on the kernel.
        out["kernel"][variant] = {}
        for gamma in (0.1, 1.5):
            total = np.zeros((4, 4))
            for s in range(150):
                Z = _features(tiny, 64, gamma, s, variant)
                total += Z @ Z.T
            out["kernel"][variant][str(gamma)] = (total / 150).tolist()
        error = lambda s, d: float(user.kernel_error(tiny, d, 0.4, np.random.default_rng(s), variant))
        out["tiny_error"][variant] = {str(d): [error(s, d) for s in range(600)] for d in (16, 64)}
        out["repeat"][variant] = [error(5, 16), error(5, 16)]

    out["measure"] = _rows(user.measure(noisy_score, [16, 100, 900], [3, 1, 4, 15, 9]))
    out["rates"] = [float(user.fit_rate([{"n_features": d, "mean": m, "se": 0.01} for d, m in zip(c["sizes"], c["means"])])) for c in RATES]
    ridge = lambda d, lam, s: float(user.ridge_error(X, y, X_test, y_test, d, GAMMA, lam, np.random.default_rng(s)))
    out["ridge"] = {"strong": [ridge(512, 40.0, s) for s in range(4)], "few": [ridge(8, LAM, s) for s in range(6)]}
    out["claims"] = {}
    for name, (phase, paired, se, model, exact) in CLAIMS.items():
        res = user.check_claims(claim_rows(phase, se), claim_rows(paired, se), claim_rows(model, 0.01), exact)
        out["claims"][name] = {k: bool(res[k]) for k in ("rate", "model", "same_accuracy")}

    # The whole experiment, run with the learner's own functions.
    phase, paired = (
        user.measure(lambda d, rng: user.kernel_error(X, d, GAMMA, rng, variant), SIZES, list(range(20))) for variant in ("phase", "paired")
    )
    model = user.measure(lambda d, rng: user.ridge_error(X, y, X_test, y_test, d, GAMMA, LAM, rng), SIZES, list(range(10)))
    exact = exact_ridge_error(X, y, X_test, y_test, GAMMA, LAM)
    res = user.check_claims(phase, paired, model, exact)
    out["real"] = {
        "phase": _rows(phase), "paired": _rows(paired), "model": _rows(model),
        "claims": {k: bool(res[k]) for k in ("rate", "model", "same_accuracy")},
        "slopes": [float(user.fit_rate(phase)), float(user.fit_rate(paired))],
    }
    return out


if __name__ == "__main__":
    print(json.dumps(run_extract()))
