from __future__ import annotations

import numpy as np

from encoder import CategoryEncoder
from target_encoder import oof_target_encode


def encode_splits(
    train_cats: list[str],
    test_cats: list[str],
    train_targets: np.ndarray,
    train_folds: np.ndarray,
    smoothing: float = 0.0,
) -> dict:
    train_enc = CategoryEncoder(unknown_id=-1)
    train_ids = train_enc.fit_transform(train_cats)

    # BUG 1: fits a brand-new encoder on test_cats, swapping IDs whenever test lacks a train category.
    test_enc = CategoryEncoder(unknown_id=-1)
    test_ids = test_enc.fit_transform(test_cats)

    oof = oof_target_encode(train_cats, train_targets, train_folds, smoothing=smoothing)
    return {
        "train_ids": train_ids,
        "test_ids": test_ids,
        "mapping": dict(train_enc.mapping_),
        "oof_means": [float(v) for v in oof],
    }
