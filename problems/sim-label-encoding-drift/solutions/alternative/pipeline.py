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
    encoder = CategoryEncoder(unknown_id=-1).fit(train_cats)
    return {
        "train_ids": encoder.transform(train_cats),
        "test_ids": encoder.transform(test_cats),
        "mapping": dict(encoder.mapping_),
        "oof_means": oof_target_encode(train_cats, train_targets, train_folds, smoothing=smoothing).tolist(),
    }
