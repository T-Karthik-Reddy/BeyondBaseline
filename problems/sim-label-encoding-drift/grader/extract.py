import json

import numpy as np

from encoder import CategoryEncoder
from pipeline import encode_splits
from target_encoder import oof_target_encode


def run_extract(seed: int = 914):
    train_cats = ["alpha", "beta", "gamma", "alpha", "beta", "gamma"]
    test_cats = ["beta", "gamma", "unseen_cat"]
    targets = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0]) + (seed % 3) * 0.1
    folds = np.array([0, 0, 0, 1, 1, 1])

    res = encode_splits(train_cats, test_cats, targets, folds, smoothing=0.0)

    # Perturb only fold-0 target for leakage check
    targets_perturbed = targets.copy()
    targets_perturbed[0] += 50.0
    oof_orig = oof_target_encode(train_cats, targets, folds, smoothing=0.0)
    oof_pert = oof_target_encode(train_cats, targets_perturbed, folds, smoothing=0.0)
    fold0_diff = float(np.max(np.abs(oof_orig[:3] - oof_pert[:3])))
    expected_row0 = float(targets[3])

    # Unseen category in training fold falls back to out-of-fold global mean
    oof_unseen = oof_target_encode(["a", "b", "c"], np.array([10.0, 0.0, 0.0]), np.array([0, 1, 1]), smoothing=0.0)

    enc = CategoryEncoder(unknown_id=-1).fit(["cat_a", "cat_b"])
    unk_val = enc.transform(["never_seen"])[0]

    return {
        "mapping": res["mapping"],
        "test_ids": res["test_ids"],
        "unk_val": unk_val,
        "fold0_diff": fold0_diff,
        "row0_oof": float(oof_orig[0]),
        "expected_row0": expected_row0,
        "unseen_fallback": float(oof_unseen[0]),
    }


if __name__ == "__main__":
    print(json.dumps(run_extract()))
