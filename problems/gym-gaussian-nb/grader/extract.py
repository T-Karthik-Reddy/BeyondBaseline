import json
import numpy as np
import solution


def run_extract(seed: int = 503):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(-1.5, 0.9, size=(80, 6))
    X1 = rng.normal(1.5, 0.9, size=(80, 6))
    X_tr = np.vstack([X0, X1])
    y_tr = np.array([0] * 80 + [1] * 80)
    X_te = np.vstack([rng.normal(-1.5, 0.9, size=(20, 6)), rng.normal(1.5, 0.9, size=(20, 6))])
    preds, lprobs = solution.gaussian_nb_predict(X_tr, y_tr, X_te)
    return {
        "preds": np.asarray(preds).tolist(),
        "prob_sums": np.exp(np.asarray(lprobs)).sum(axis=1).tolist(),
        "acc": float(np.mean(np.asarray(preds) == np.array([0] * 20 + [1] * 20))),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
